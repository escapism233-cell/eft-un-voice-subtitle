from __future__ import annotations
import os

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import (  # noqa: E402
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    compute_log_mel,
    load_audio_16k_mono,
    pad_or_crop_window,
    window_to_pooled_descriptor,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
INDEX_PATH = ROOT / "indexes" / "baseline_index.npz"
META_PATH = ROOT / "indexes" / "baseline_meta.json"


def build_index(hop_sec: float = 0.5, max_windows_per_tape: int = 80) -> None:
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT audio_id, file_path, category, sub_source, clip_name, phrase_group_id, duration_sec, role "
        "FROM audio_entries WHERE role IN ('target', 'long_tape_baseline') ORDER BY audio_id"
    ).fetchall()
    conn.close()

    hop = int(SAMPLE_RATE * hop_sec)
    vecs: list[np.ndarray] = []
    win_audio_ids: list[str] = []
    win_pg_ids: list[str] = []
    audio_meta: dict[str, dict[str, Any]] = {}

    for i, r in enumerate(rows, 1):
        aid = r["audio_id"]
        pg = r["phrase_group_id"] or aid
        a16 = load_audio_16k_mono(ROOT / r["file_path"])
        audio_meta[aid] = {
            "category": r["category"],
            "sub_source": r["sub_source"],
            "clip_name": r["clip_name"],
            "phrase_group_id": pg,
            "duration_sec": float(r["duration_sec"]),
            "role": r["role"],
        }

        if len(a16) <= WINDOW_SAMPLES:
            w = pad_or_crop_window(a16, WINDOW_SAMPLES, center=True)
            mel = compute_log_mel(w, cmvn=True)
            vecs.append(window_to_pooled_descriptor(mel, n_segments=6))
            win_audio_ids.append(aid)
            win_pg_ids.append(pg)
        else:
            starts = list(range(0, len(a16) - WINDOW_SAMPLES + 1, hop))
            last_s = len(a16) - WINDOW_SAMPLES
            center_s = last_s // 2
            if center_s not in starts:
                starts.append(center_s)
            if last_s not in starts:
                starts.append(last_s)
            starts.sort()
            # For very long tapes (23-132s), stride uniformly so index stays compact
            if r["role"] == "long_tape_baseline" and len(starts) > max_windows_per_tape:
                idxs = np.linspace(0, len(starts) - 1, max_windows_per_tape, dtype=int)
                starts = [starts[k] for k in idxs]
            for s in starts:
                w = a16[s : s + WINDOW_SAMPLES]
                mel = compute_log_mel(w, cmvn=True)
                vecs.append(window_to_pooled_descriptor(mel, n_segments=6))
                win_audio_ids.append(aid)
                win_pg_ids.append(pg)

        if i % 500 == 0 or i == len(rows):
            print(f"  indexed {i}/{len(rows)} clips ({len(vecs)} windows, {time.perf_counter() - t0:.1f}s)...", flush=True)

    matrix = np.vstack(vecs).astype(np.float32)
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(INDEX_PATH),
        matrix=matrix,
        audio_ids=np.array(win_audio_ids),
        phrase_group_ids=np.array(win_pg_ids),
    )
    META_PATH.write_text(
        json.dumps(
            {
                "clip_count": len(rows),
                "window_count": len(vecs),
                "dim": int(matrix.shape[1]),
                "hop_sec": hop_sec,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "audio_meta": audio_meta,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Baseline index saved: {INDEX_PATH} | shape={matrix.shape} | size={INDEX_PATH.stat().st_size / (1024*1024):.2f} MiB")


class BaselineMatcher:
    def __init__(self, index_path: Path = INDEX_PATH):
        data = np.load(str(index_path), allow_pickle=False)
        self.matrix: np.ndarray = data["matrix"].astype(np.float32, copy=False)
        self.audio_ids: np.ndarray = data["audio_ids"]
        self.pg_ids: np.ndarray = data["phrase_group_ids"]

    def match_audio(self, audio_16k: np.ndarray, threshold: float = 0.0) -> tuple[str | None, str | None, float, float]:
        t0 = time.perf_counter()
        w = pad_or_crop_window(audio_16k, WINDOW_SAMPLES, center=True)
        mel = compute_log_mel(w, cmvn=True)
        q = window_to_pooled_descriptor(mel, n_segments=6)
        scores = self.matrix @ q
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        if best_score < threshold:
            return None, None, best_score, lat_ms
        return str(self.audio_ids[best_idx]), str(self.pg_ids[best_idx]), best_score, lat_ms


if __name__ == "__main__":
    build_index()
