#!/usr/bin/env python3
"""Smoke d'entraînement Whisper CPU (gratuit, sans GPU) sur sous-ensemble JML local.

- Données : clips déjà extraits sous training_local/audio/audio/transcribed/
- Manifests : splits locuteur-disjoints du repo DOKUN (train/dev)
- Modèle : whisper-tiny par défaut, encodeur gelé (RAM limitée), décodeur entraîné
- Évalue le WER sur dev avant/après, sauvegarde le modèle entraîné.

Usage :
    /usr/bin/python3.12 training_local/train_cpu_smoke.py --max-steps 2 --dev-eval 5
    /usr/bin/python3.12 training_local/train_cpu_smoke.py --epochs 1 --dev-eval 20
"""
import argparse
import json
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
SPLITS_DIR = Path.home() / "Documents/myProjects/pitchlab_dokun/storage/app/corpus/jml_splits"
AUDIO_ROOT = ROOT / "audio"


def load_audio(path: Path, target_sr: int = 16000) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        raw = w.readframes(n)
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != target_sr:
        x_old = np.linspace(0, 1, num=len(audio))
        x_new = np.linspace(0, 1, num=int(len(audio) * target_sr / sr))
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    return audio


def load_rows(split: str, limit: int, offset: int = 0) -> list[dict]:
    rows = []
    skipped = 0
    for line in (SPLITS_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        audio = AUDIO_ROOT / r["audio_path"]
        if audio.exists():
            if skipped < offset:
                skipped += 1
                continue
            rows.append({"audio": audio, "text": unicodedata.normalize("NFC", r["text_fon"]).strip()})
        if len(rows) >= limit:
            break
    return rows


class AsrDataset(Dataset):
    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        audio = load_audio(row["audio"])
        feats = self.processor.feature_extractor(
            audio, sampling_rate=16000, padding="max_length", truncation=True
        )["input_features"]
        feats = np.asarray(feats, dtype=np.float32)
        if feats.ndim == 3:
            feats = feats[0]
        labels = self.processor.tokenizer(row["text"]).input_ids
        return {"input_features": np.asarray(feats, dtype=np.float32), "labels": labels}


def collate(batch, pad_id):
    max_len = max(len(b["labels"]) for b in batch)
    labels = []
    for b in batch:
        ids = b["labels"] + [pad_id] * (max_len - len(b["labels"]))
        labels.append([-100 if t == pad_id else t for t in ids])
    return {
        "input_features": torch.tensor(np.stack([b["input_features"] for b in batch])),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def evaluate(model, rows, processor, n, rep_penalty=1.0, no_repeat=0, num_beams=1):
    import jiwer

    model.eval()
    refs, preds = [], []
    for row in rows[:n]:
        audio = load_audio(row["audio"])
        feats = processor.feature_extractor(
            audio, sampling_rate=16000, padding="max_length", truncation=True
        )["input_features"]
        feats_t = torch.tensor(np.asarray(feats, dtype=np.float32))
        if feats_t.dim() == 2:
            feats_t = feats_t.unsqueeze(0)
        gen_kwargs = {"max_new_tokens": 120}
        if rep_penalty and rep_penalty > 1.0:
            gen_kwargs["repetition_penalty"] = rep_penalty
        if no_repeat and no_repeat > 0:
            gen_kwargs["no_repeat_ngram_size"] = no_repeat
        if num_beams and num_beams > 1:
            gen_kwargs["num_beams"] = num_beams
        ids = model.generate(input_features=feats_t, **gen_kwargs)
        pred = processor.batch_decode(ids, skip_special_tokens=True)[0]
        refs.append(unicodedata.normalize("NFC", row["text"]).strip())
        preds.append(unicodedata.normalize("NFC", pred).strip())
    model.train()
    for r, p in list(zip(refs, preds))[:3]:
        print(f"  REF: {r}\n  PRD: {p}")
    return float(jiwer.wer(refs, preds)) if refs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-n", type=int, default=800)
    ap.add_argument("--train-offset", type=int, default=0, help="Saute les N premiers clips train existants (tranches suivantes)")
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--dev-eval", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--unfreeze-encoder", action="store_true", help="Entraîner aussi l'encodeur (défaut : gelé)")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="Pénalité de répétition à la génération (éval)")
    ap.add_argument("--no-repeat", type=int, default=0, help="Taille de n-gramme interdit répété à la génération (éval)")
    ap.add_argument("--num-beams", type=int, default=1, help="Beam search à la génération (éval, défaut 1=glouton)")
    ap.add_argument("--output", type=Path, default=ROOT / "models/whisper-tiny-fon-smoke")
    args = ap.parse_args()

    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    torch.set_num_threads(4)
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.config.forced_decoder_ids = None
    if not args.unfreeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False
    pad_id = processor.tokenizer.pad_token_id

    train_rows = load_rows("train", args.train_n, args.train_offset)
    dev_rows = load_rows("dev", args.dev_n)
    enc_state = "dégelé" if args.unfreeze_encoder else "gelé"
    print(f"train={len(train_rows)} dev={len(dev_rows)} modèle={args.model} (encodeur {enc_state})", flush=True)

    print("Évaluation AVANT entraînement...", flush=True)
    t0 = time.time()
    wer0 = evaluate(model, dev_rows, processor, args.dev_eval, args.rep_penalty, args.no_repeat, args.num_beams)
    print(f"WER avant = {wer0:.3f} ({time.time()-t0:.0f}s)", flush=True)
    if args.eval_only:
        return 0

    ds = AsrDataset(train_rows, processor)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True,
                          collate_fn=lambda b: collate(b, pad_id), num_workers=0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    step = 0
    for epoch in range(args.epochs):
        for batch in loader:
            out = model(input_features=batch["input_features"], labels=batch["labels"])
            out.loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"epoch {epoch} step {step} loss={out.loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
            if step % 100 == 0:
                ckpt = args.output / f"checkpoint-step{step}"
                model.save_pretrained(str(ckpt))
                processor.save_pretrained(str(ckpt))
                print(f"checkpoint sauvegardé : {ckpt}", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        if args.max_steps and step >= args.max_steps:
            break

    print("Évaluation APRÈS entraînement...", flush=True)
    wer1 = evaluate(model, dev_rows, processor, args.dev_eval, args.rep_penalty, args.no_repeat, args.num_beams)
    print(f"WER avant={wer0:.3f} après={wer1:.3f} ({time.time()-t0:.0f}s total)", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output))
    processor.save_pretrained(str(args.output))
    print(f"Modèle sauvegardé : {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
