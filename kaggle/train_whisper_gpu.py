#!/usr/bin/env python3
"""Fine-tuning complet Whisper (encodeur + décodeur) pour le fon — GPU (Kaggle gratuit / T4).

Différences avec la phase CPU décodeur-seul (voir README.md racine) :
- entraînement COMPLET encodeur+décodeur via Seq2SeqTrainer, lr faible (1e-5) + warmup + cosine
- checkpoint sauvegardé à chaque epoch (save_total_limit=3)
- évaluation WER sur dev (locuteur-disjoint), plafonnée à --dev-cap clips pour la génération

Prérequis : voir kaggle/README.md (préparation des données via prepare_jml.py).

Exemples :
    # Smoke test (~1 000 clips, quelques minutes sur T4)
    python3 kaggle/train_whisper_gpu.py --max-clips 1000 --epochs 1 --output out/smoke

    # Run complet (sous-ensemble téléchargé par prepare_jml.py --num-tars 3)
    python3 kaggle/train_whisper_gpu.py --model openai/whisper-small --epochs 2 \
        --output out/whisper-fon-v1
"""
import argparse
import json
import unicodedata
import wave
from pathlib import Path


def load_audio(path: str, target_sr: int = 16000):
    """Charge un WAV PCM 16 bits mono en float32 [-1, 1], rééchantillonné si besoin."""
    import numpy as np

    with wave.open(path, "rb") as w:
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


def load_split(manifest_dir: Path, split: str, audio_root: Path, limit: int | None) -> list[dict]:
    rows = []
    skipped = 0
    for line in (manifest_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        audio = audio_root / row["audio_path"]
        if not audio.exists():
            skipped += 1
            continue
        text = unicodedata.normalize("NFC", row["text_fon"]).strip()
        rows.append({"audio": str(audio), "text": text})
        if limit and len(rows) >= limit:
            break
    print(f"{split} : {len(rows)} clips utilisables ({skipped} audios absents ignorés)")
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/jml"))
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--output", type=Path, default=Path("out/whisper-fon-v1"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-clips", type=int, default=None, help="Plafond train (smoke test)")
    ap.add_argument("--dev-cap", type=int, default=500, help="Plafond dev pour l'évaluation WER")
    args = ap.parse_args()

    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
        WhisperForConditionalGeneration,
        WhisperProcessor,
    )

    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model)
    model.config.forced_decoder_ids = None
    model.config.use_cache = False

    train_rows = load_split(args.data_dir, "train", args.data_dir, args.max_clips)
    dev_rows = load_split(args.data_dir, "dev", args.data_dir, args.dev_cap)
    if not train_rows:
        raise SystemExit("Aucun audio d'entraînement trouvé — lancer d'abord kaggle/prepare_jml.py.")

    def featurize(rows):
        feats, labels = [], []
        for i in range(0, len(rows), 64):
            chunk = rows[i:i + 64]
            audios = [load_audio(r["audio"], 16000) for r in chunk]
            inputs = processor.feature_extractor(audios, sampling_rate=16000, padding="max_length", truncation=True)
            arr = np.asarray(inputs["input_features"], dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[None, :, :]
            feats.extend(list(arr))
            labels.extend(processor.tokenizer([r["text"] for r in chunk]).input_ids)
        return {"input_features": feats, "labels": labels}

    train_ds = Dataset.from_dict(featurize(train_rows))
    eval_ds = Dataset.from_dict(featurize(dev_rows)) if dev_rows else None

    def compute_metrics(eval_pred):
        import jiwer

        pred_ids, label_ids = eval_pred
        norm = lambda s: unicodedata.normalize("NFC", s).strip()
        preds = [norm(p) for p in processor.batch_decode(pred_ids, skip_special_tokens=True)]
        refs = [norm(r) for r in processor.batch_decode(label_ids, skip_special_tokens=True)]
        return {"wer": jiwer.wer(refs, preds)}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(args.output),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=20,
        save_strategy="epoch",
        save_total_limit=3,
        eval_strategy="epoch" if eval_ds is not None else "no",
        predict_with_generate=True,
        generation_max_length=225,
        fp16=torch.cuda.is_available(),
        report_to=[],
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(processor.feature_extractor, model=model),
        processing_class=processor,
        compute_metrics=compute_metrics if eval_ds is not None else None,
    )
    trainer.train()
    trainer.save_model(str(args.output / "final"))
    processor.save_pretrained(str(args.output / "final"))
    print(f"Modèle sauvegardé dans {args.output / 'final'}")
    print("Récupération : télécharger le dossier de sortie du notebook Kaggle (Save Version -> Output) ou zipper out/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
