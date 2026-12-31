from __future__ import annotations
import os

import sqlite3
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, load_audio_16k_mono, mix_snr  # noqa: E402

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
ZH_VAL_ROOT = ROOT / "data" / "val_zh_chat"
NOISE_ROOT = ROOT / "data" / "noise_pool"
OUT_WAV = ROOT / "reports" / "e2e_zh_extraction_mix.wav"

_LP = butter(4, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
_VOIP = butter(3, [200.0, 5600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")


def voip(w: np.ndarray) -> np.ndarray:
    orig = float(np.sqrt(np.mean(np.square(w))))
    b = sosfiltfilt(_VOIP, w.astype(np.float64)).astype(np.float32)
    c = np.tanh(b * 2.1) / 2.1
    nw = float(np.sqrt(np.mean(np.square(c))))
    return (c * (orig / nw)).astype(np.float32) if (orig > 1e-6 and nw > 1e-6) else c


def main() -> int:
    rng = np.random.default_rng(2026)
    total_sec = 30.0
    buf = rng.normal(0.0, 1.5e-4, size=int(total_sec * SAMPLE_RATE)).astype(np.float32)

    zh_files = sorted((ZH_VAL_ROOT / "magicdata").glob("*.wav"))[:3] + sorted((ZH_VAL_ROOT / "gaming_tts").glob("*.wav"))[:3]
    if len(zh_files) < 5:
        zh_files = sorted(ZH_VAL_ROOT.rglob("*.wav"))[:6]
    zh_wavs = [voip(load_audio_16k_mono(p)) for p in zh_files]

    # 0.5s – 9.0s: pure low-volume unseen Chinese Discord chat (-12 dB to -6 dB)
    pos = int(0.5 * SAMPLE_RATE)
    for idx, zw in enumerate(zh_wavs[:5]):
        att = float(rng.uniform(-12.0, -6.0))
        seg = zw * (10.0 ** (att / 20.0))
        end = min(len(buf), pos + len(seg))
        buf[pos:end] += seg[: end - pos]
        pos = end + int(0.1 * SAMPLE_RATE)
        if pos >= int(9.0 * SAMPLE_RATE):
            break

    # 9.5s – 11.5s: quiet footsteps only
    foot_files = sorted((NOISE_ROOT / "movement").glob("*.wav"))
    if foot_files:
        fw = load_audio_16k_mono(foot_files[0]) * (10.0 ** (-12.0 / 20.0))
        s0 = int(9.5 * SAMPLE_RATE)
        e0 = min(len(buf), s0 + len(fw), int(11.5 * SAMPLE_RATE))
        buf[s0:e0] += fw[: e0 - s0]

    # Pick 3 distinct priority=high extraction commands (Disarm, NoRunning, Warning)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    picks = []
    for bank in ("Disarm", "NoRunning", "Warning"):
        r = conn.execute(
            "SELECT audio_id, clip_name, phrase_group_id, file_path, zh_text, action_type, duration_sec "
            "FROM audio_entries WHERE role='target' AND category='un_voice' AND priority='high' AND tag_banks=? "
            "AND duration_sec BETWEEN 1.8 AND 3.2 ORDER BY audio_id LIMIT 1",
            (bank,),
        ).fetchone()
        if r:
            picks.append(dict(r))
    conn.close()
    assert len(picks) == 3, f"Expected 3 picks, got {picks}"

    # Place at 12.0s (-12dB), 18.0s (-14dB), 24.0s (-13dB), each overlapped with unseen Chinese chat (+9 to +11 dB SNR)
    placements = [(12.0, -12.0, 10.0), (18.0, -14.0, 9.0), (24.0, -13.0, 11.0)]
    for i, (p_meta, (ts, gain_db, snr_db)) in enumerate(zip(picks, placements)):
        tw = load_audio_16k_mono(ROOT / p_meta["file_path"])
        tw = sosfiltfilt(_LP, tw.astype(np.float64)).astype(np.float32) * (10.0 ** (gain_db / 20.0))
        zh_bg = zh_wavs[i % len(zh_wavs)]
        mixed = mix_snr(tw, zh_bg, snr_db, rng)
        s0 = int(ts * SAMPLE_RATE)
        e0 = min(len(buf), s0 + len(mixed))
        buf[s0:e0] += mixed[: e0 - s0]
        print(f"Placed @{ts}s ({gain_db}dB + zh@{snr_db}dB): {p_meta['phrase_group_id']} | {p_meta['clip_name']} | {p_meta['zh_text']}")

    buf = np.clip(buf, -0.99, 0.99)
    OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(OUT_WAV), buf, SAMPLE_RATE, subtype="PCM_16")
    print(f"Saved E2E mix: {OUT_WAV} ({len(buf)/SAMPLE_RATE:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
