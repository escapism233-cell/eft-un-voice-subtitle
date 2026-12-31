from __future__ import annotations
import os

import json
import random
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from baseline.fingerprint import BaselineMatcher  # noqa: E402
from common.audio_features import (  # noqa: E402
    WINDOW_SAMPLES,
    apply_radio_bandpass,
    load_audio_16k_mono,
    mix_snr,
    pad_or_crop_window,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
NOISE_ROOT = ROOT / "data" / "noise_pool"
NEG_ROOT = ROOT / "data" / "hard_negatives"
OUT_PATH = ROOT / "reports" / "baseline_benchmark.json"


def sample_targets(rng: random.Random) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    quotas = [
        ("un_voice_en", "role='target' AND category='un_voice' AND lang_hint='en'", 110),
        ("un_voice_ru", "role='target' AND category='un_voice' AND lang_hint='ru'", 40),
        ("radio_dialogue", "role='target' AND category='radio_dialogue'", 35),
        ("radio_cue", "role='target' AND category='radio_cue'", 15),
    ]
    picked: list[dict[str, Any]] = []
    for label, where_sql, n in quotas:
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM audio_entries WHERE {where_sql}")]
        rng.shuffle(rows)
        for r in rows[:n]:
            r["_grp"] = label
            picked.append(r)
    conn.close()
    return picked


def main() -> int:
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    matcher = BaselineMatcher()

    targets = sample_targets(rng)
    # Load noise files
    combat_noise_paths = []
    for sub in ("gunshots", "movement", "explosions", "item_drops"):
        combat_noise_paths.extend(sorted((NOISE_ROOT / sub).glob("*.wav")))
    radio_noise_paths = sorted((NOISE_ROOT / "radio_static").glob("*.wav"))
    neg_paths = sorted(NEG_ROOT.rglob("*.wav"))
    all_noise_paths = sorted(NOISE_ROOT.rglob("*.wav"))

    rng.shuffle(all_noise_paths)
    rng.shuffle(neg_paths)
    reject_samples = [(p, "noise") for p in all_noise_paths[:50]] + [(p, "hard_neg") for p in neg_paths[:50]]

    print(f"Benchmarking BaselineMatcher on {len(targets)} targets + {len(reject_samples)} reject clips...", flush=True)

    # Preload waveforms for consistent across-condition comparison
    target_wavs = [pad_or_crop_window(load_audio_16k_mono(ROOT / r["file_path"]), WINDOW_SAMPLES, center=True) for r in targets]
    combat_wavs = [load_audio_16k_mono(p) for p in rng.sample(combat_noise_paths, min(200, len(combat_noise_paths)))]
    radio_wavs = [load_audio_16k_mono(p) for p in radio_noise_paths]

    conditions = ["clean", "radio_filtered", "tarkov_noise_10dB", "tarkov_noise_5dB", "tarkov_noise_0dB"]
    results: dict[str, Any] = {}

    for cond in conditions:
        top1_clip = 0
        top1_pg = 0
        lats: list[float] = []
        scores_ok: list[float] = []
        for idx, (r, wav) in enumerate(zip(targets, target_wavs)):
            if cond == "clean":
                q = wav
            elif cond == "radio_filtered":
                bp = apply_radio_bandpass(wav)
                rn = radio_wavs[idx % len(radio_wavs)] if radio_wavs else np.zeros_like(bp)
                q = mix_snr(bp, rn, 12.0, np_rng)
            elif cond == "tarkov_noise_10dB":
                q = mix_snr(wav, combat_wavs[idx % len(combat_wavs)], 10.0, np_rng)
            elif cond == "tarkov_noise_5dB":
                q = mix_snr(wav, combat_wavs[(idx + 37) % len(combat_wavs)], 5.0, np_rng)
            else:
                q = mix_snr(wav, combat_wavs[(idx + 73) % len(combat_wavs)], 0.0, np_rng)

            pred_aid, pred_pg, score, lat_ms = matcher.match_audio(q, threshold=0.0)
            lats.append(lat_ms)
            if pred_aid == r["audio_id"]:
                top1_clip += 1
                scores_ok.append(score)
            if pred_pg == (r["phrase_group_id"] or r["audio_id"]):
                top1_pg += 1

        results[cond] = {
            "n": len(targets),
            "top1_clip_acc": round(top1_clip / len(targets), 4),
            "top1_pg_acc": round(top1_pg / len(targets), 4),
            "mean_correct_score": round(float(np.mean(scores_ok)), 4) if scores_ok else 0.0,
            "mean_latency_ms": round(float(np.mean(lats)), 3),
        }
        print(
            f"  [{cond:<18}] clip_acc={results[cond]['top1_clip_acc']*100:6.2f}% | "
            f"pg_acc={results[cond]['top1_pg_acc']*100:6.2f}% | "
            f"mean_score={results[cond]['mean_correct_score']:.4f} | "
            f"lat={results[cond]['mean_latency_ms']:.2f}ms",
            flush=True,
        )

    # Reject FPR check across thresholds
    rej_scores = []
    for p, kind in reject_samples:
        wav = pad_or_crop_window(load_audio_16k_mono(p), WINDOW_SAMPLES, center=True)
        _, _, sc, _ = matcher.match_audio(wav, threshold=0.0)
        rej_scores.append((kind, sc))

    fpr_by_thr: dict[str, Any] = {}
    for thr in (0.75, 0.80, 0.85, 0.90):
        n_all = sum(1 for _, s in rej_scores if s >= thr)
        n_noi = sum(1 for k, s in rej_scores if k == "noise" and s >= thr)
        n_neg = sum(1 for k, s in rej_scores if k == "hard_neg" and s >= thr)
        fpr_by_thr[f"{thr:.2f}"] = {
            "overall_fpr": round(n_all / len(rej_scores), 4),
            "noise_fpr": round(n_noi / 50, 4),
            "hard_neg_fpr": round(n_neg / 50, 4),
        }
    print("  Reject FPR (50 noise + 50 hard_neg):")
    for thr, vals in fpr_by_thr.items():
        print(f"    thr={thr}: overall={vals['overall_fpr']*100:5.1f}% (noise={vals['noise_fpr']*100:5.1f}%, hard_neg={vals['hard_neg_fpr']*100:5.1f}%)")

    report = {
        "index_windows": int(matcher.matrix.shape[0]),
        "index_dim": int(matcher.matrix.shape[1]),
        "target_sample_count": len(targets),
        "reject_sample_count": len(reject_samples),
        "conditions": results,
        "reject_fpr_by_threshold": fpr_by_thr,
        "reject_score_percentiles": {
            "p50": round(float(np.percentile([s for _, s in rej_scores], 50)), 4),
            "p90": round(float(np.percentile([s for _, s in rej_scores], 90)), 4),
            "max": round(float(np.max([s for _, s in rej_scores])), 4),
        },
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
