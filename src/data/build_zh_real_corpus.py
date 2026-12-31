from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import av
import numpy as np
import soundfile as sf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
SAMPLE_RATE = 16000
CLIP_LEN = SAMPLE_RATE * 2  # 2.0s

TRAIN_DIR = ROOT / "data" / "hard_negatives" / "zh_real_train"
VAL_DIR = ROOT / "data" / "val_zh_real"
VAL_CLIPS_DIR = VAL_DIR / "clips"


def decode_16k_mono(path: Path) -> np.ndarray:
    c = av.open(str(path))
    st = c.streams.audio[0]
    rs = av.audio.resampler.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
    chunks: list[np.ndarray] = []
    for f in c.decode(st):
        for rf in rs.resample(f):
            a = rf.to_ndarray()
            chunks.append((a[0] if a.ndim == 2 else a).astype(np.float32, copy=False))
    for rf in rs.resample(None):
        a = rf.to_ndarray()
        chunks.append((a[0] if a.ndim == 2 else a).astype(np.float32, copy=False))
    c.close()
    wav = np.concatenate(chunks)
    peak = float(np.max(np.abs(wav)))
    if peak > 0.99:
        wav = wav * (0.99 / peak)
    return wav.astype(np.float32)


def write_clips(wav: np.ndarray, out_dir: Path, prefix: str, min_rms: float = 0.002) -> int:
    cnt = 0
    for s in range(0, len(wav) - CLIP_LEN + 1, CLIP_LEN):
        seg = wav[s : s + CLIP_LEN]
        rms = float(np.sqrt(np.mean(np.square(seg))))
        if rms < min_rms:
            continue
        out_path = out_dir / f"{prefix}_{cnt:04d}.wav"
        sf.write(str(out_path), seg, SAMPLE_RATE, subtype="PCM_16")
        cnt += 1
    return cnt


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chronologically split user-supplied local voice-chat videos/audio into leak-free train/val clips."
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        action="append",
        required=True,
        type=Path,
        help="Path to a local video/audio file (repeatable). Use only media you are authorized to process locally.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Fraction from start used for training (default 0.70)")
    parser.add_argument("--gap-sec", type=float, default=5.0, help="Safety gap in seconds between train and val (default 5.0)")
    parser.add_argument("--min-rms", type=float, default=0.002, help="Skip near-silence 2s clips below this RMS")
    args = parser.parse_args()

    for d in (TRAIN_DIR, VAL_CLIPS_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    total_tr, total_va = 0, 0
    for idx, src in enumerate(args.inputs, start=1):
        tag = f"src{idx:02d}"
        wav = decode_16k_mono(src)
        dur = len(wav) / SAMPLE_RATE
        tr_end_s = max(2.0, dur * args.train_ratio - args.gap_sec * 0.5)
        va_start_s = min(dur - 2.0, tr_end_s + args.gap_sec)
        if not (0.0 < tr_end_s < va_start_s < dur):
            raise RuntimeError(f"Invalid split bounds for {src.name}: dur={dur:.1f}s")

        tr_wav = wav[: int(tr_end_s * SAMPLE_RATE)]
        va_wav = wav[int(va_start_s * SAMPLE_RATE) :]

        n_tr = write_clips(tr_wav, TRAIN_DIR, f"{tag}_tr", min_rms=args.min_rms)
        n_va = write_clips(va_wav, VAL_CLIPS_DIR, f"{tag}_va", min_rms=args.min_rms)
        tail_path = VAL_DIR / f"{tag}_val_tail.wav"
        sf.write(str(tail_path), va_wav, SAMPLE_RATE, subtype="PCM_16")

        total_tr += n_tr
        total_va += n_va
        print(
            f"[{tag}] total={dur:.1f}s | train=[0..{tr_end_s:.1f}s] -> {n_tr} clips | "
            f"gap=[{tr_end_s:.1f}..{va_start_s:.1f}s] | val=[{va_start_s:.1f}..{dur:.1f}s] -> {n_va} clips"
        )

    print(f"DONE: zh_real_train={total_tr} clips | val_zh_real={total_va} clips | 0s overlap guaranteed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
