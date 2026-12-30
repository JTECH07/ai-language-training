#!/usr/bin/env python3
"""Prépare les données JML pour l'entraînement GPU (Kaggle gratuit).

- Télécharge transcribed.csv depuis Hugging Face (JaimeMaLangue/JML-fon-speech-v1, CC BY 4.0)
- Génère des splits locuteur-disjoints train/dev/test (hash du speaker_id : 85/7/8)
- Télécharge et extrait les N premiers tar audio transcrits (streaming : le .tar
  n'est jamais stocké, seuls les WAV extraits restent — compatible avec le disque limité de Kaggle)

Usage :
    python3 kaggle/prepare_jml.py --num-tars 3
    python3 kaggle/prepare_jml.py --num-tars 0 --csv /chemin/transcribed.csv   # splits seuls (test offline)
"""
import argparse
import csv
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

HF_BASE = "https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1/resolve/main"


def split_for_speaker(speaker_id: str) -> str:
    bucket = int(hashlib.md5(speaker_id.encode()).hexdigest()[:8], 16) % 100
    if bucket < 85:
        return "train"
    if bucket < 92:
        return "dev"
    return "test"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-tars", type=int, default=3, help="Nombre de tar audio_transcribed_*.tar à extraire")
    ap.add_argument("--workdir", type=Path, default=Path("data/jml"))
    ap.add_argument("--csv", type=Path, default=None, help="transcribed.csv local (sinon téléchargé depuis HF)")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    csv_path = args.csv or (args.workdir / "transcribed.csv")
    if not csv_path.exists():
        url = f"{HF_BASE}/transcribed.csv"
        print(f"Téléchargement {url} ...")
        urllib.request.urlretrieve(url, csv_path)

    counts = {"train": [0, 0.0], "dev": [0, 0.0], "test": [0, 0.0]}
    files = {name: (args.workdir / f"{name}.jsonl").open("w", encoding="utf-8") for name in counts}
    with csv_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            text = (row.get("transcription") or "").strip()
            if not text:
                continue
            split = split_for_speaker(row.get("speaker_id") or "")
            try:
                duration = float(row.get("duration") or 0)
            except ValueError:
                duration = 0.0
            files[split].write(json.dumps({
                "audio_path": row.get("audio_path"),
                "text_fon": text,
                "speaker_id": row.get("speaker_id") or "",
                "duration_seconds": duration,
            }, ensure_ascii=False) + "\n")
            counts[split][0] += 1
            counts[split][1] += duration
    for fh in files.values():
        fh.close()
    for name, (n, dur) in counts.items():
        print(f"{name} : {n} clips, {dur / 3600:.1f} h -> {args.workdir / (name + '.jsonl')}")

    for i in range(args.num_tars):
        marker = args.workdir / f".tar_{i:03d}.done"
        if marker.exists():
            print(f"tar {i:03d} : déjà extrait, ignoré")
            continue
        url = f"{HF_BASE}/audio_transcribed_{i:03d}.tar"
        print(f"tar {i:03d} : téléchargement + extraction en streaming (sans stocker le .tar) ...")
        cmd = f"curl -sL '{url}' | tar -xf - -C '{args.workdir}'"
        subprocess.run(cmd, shell=True, check=True)
        marker.touch()

    total_missing = 0
    for split in ("train", "dev", "test"):
        rows = [json.loads(l) for l in (args.workdir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        present = sum(1 for r in rows if (args.workdir / r["audio_path"]).exists())
        print(f"{split} : {present}/{len(rows)} audios présents")
        total_missing += len(rows) - present
    if total_missing:
        print(f"Note : {total_missing} audios absents (tar non téléchargés) — l'entraînement utilisera le sous-ensemble présent, c'est voulu.")
    print("Préparation terminée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
