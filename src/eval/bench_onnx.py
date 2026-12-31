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
import onnxruntime as ort

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import (  # noqa: E402
    WINDOW_SAMPLES,
    apply_radio_bandpass,
    compute_log_mel,
    load_audio_16k_mono,
    mix_snr,
    pad_or_crop_window,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
NOISE_ROOT = ROOT / "data" / "noise_pool"
NEG_ROOT = ROOT / "data" / "hard_negatives"
ONNX_PATH = ROOT / "models" / "eft_voice_cls.onnx"
LABELS_PATH = ROOT / "models" / "labels.json"
BASELINE_JSON = ROOT / "reports" / "baseline_benchmark.json"
OUT_PATH = ROOT / "reports" / "onnx_benchmark.json"


def softmax_1d(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e))


def sample_targets(rng: random.Random) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    quotas = [
        ("un_voice_en", "enabled_for_train=1 AND role='target' AND category='un_voice' AND lang_hint='en'", 110),
        ("un_voice_ru", "enabled_for_train=1 AND role='target' AND category='un_voice' AND lang_hint='ru'", 40),
        ("radio_dialogue", "enabled_for_train=1 AND role='target' AND category='radio_dialogue'", 35),
        ("radio_cue", "enabled_for_train=1 AND role='target' AND category='radio_cue'", 15),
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

    labels_data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    key_to_idx = {item["label_key"]: item["class_idx"] for item in labels_data["labels"]}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    active_providers = sess.get_providers()
    print(f"ONNX loaded: {ONNX_PATH} ({ONNX_PATH.stat().st_size / (1024*1024):.2f} MiB) | providers={active_providers}", flush=True)

    targets = sample_targets(rng)
    combat_noise_paths = []
    for sub in ("gunshots", "movement", "explosions", "item_drops"):
        combat_noise_paths.extend(sorted((NOISE_ROOT / sub).glob("*.wav")))
    radio_noise_paths = sorted((NOISE_ROOT / "radio_static").glob("*.wav"))
    neg_paths = sorted(NEG_ROOT.rglob("*.wav"))
    all_noise_paths = sorted(NOISE_ROOT.rglob("*.wav"))

    rng.shuffle(all_noise_paths)
    rng.shuffle(neg_paths)
    reject_samples = [(p, "noise") for p in all_noise_paths[:50]] + [(p, "hard_neg") for p in neg_paths[:50]]

    target_wavs = [pad_or_crop_window(load_audio_16k_mono(ROOT / r["file_path"]), WINDOW_SAMPLES, center=True) for r in targets]
    target_labels = []
    for r in targets:
        lk = r["phrase_group_id"] or r["audio_id"]
        if lk not in key_to_idx:
            raise KeyError(f"Target label key {lk!r} missing from labels.json")
        target_labels.append(key_to_idx[lk])
    combat_wavs = [load_audio_16k_mono(p) for p in rng.sample(combat_noise_paths, min(200, len(combat_noise_paths)))]
    radio_wavs = [load_audio_16k_mono(p) for p in radio_noise_paths]
    neg_wavs = [pad_or_crop_window(load_audio_16k_mono(p), WINDOW_SAMPLES, center=True) for p, k in reject_samples if k == "hard_neg"]

    conditions = ["clean", "radio_filtered", "tarkov_noise_10dB", "tarkov_noise_5dB", "tarkov_noise_0dB", "overlap_speech_9dB"]
    results: dict[str, Any] = {}

    for cond in conditions:
        top1 = 0
        top5 = 0
        lats_total: list[float] = []
        lats_ort: list[float] = []
        confs_ok: list[float] = []
        bg_rej = 0

        for idx, (r, wav, y_true) in enumerate(zip(targets, target_wavs, target_labels)):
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
            elif cond == "tarkov_noise_0dB":
                q = mix_snr(wav, combat_wavs[(idx + 73) % len(combat_wavs)], 0.0, np_rng)
            else:
                q = mix_snr(wav, neg_wavs[idx % len(neg_wavs)], 9.0, np_rng)

            t0 = time.perf_counter()
            mel = compute_log_mel(q, cmvn=True)[None, None, :, :].astype(np.float32)
            t1 = time.perf_counter()
            logits = sess.run(None, {"log_mel": mel})[0][0]
            t2 = time.perf_counter()
            probs = softmax_1d(logits)
            lats_total.append((t2 - t0) * 1000.0)
            lats_ort.append((t2 - t1) * 1000.0)

            pred = int(np.argmax(probs))
            if pred == 0:
                bg_rej += 1
            if pred == y_true:
                top1 += 1
                confs_ok.append(float(probs[pred]))
            top5_idx = np.argpartition(probs, -5)[-5:]
            if y_true in top5_idx:
                top5 += 1

        results[cond] = {
            "n": len(targets),
            "top1_pg_acc": round(top1 / len(targets), 4),
            "top5_pg_acc": round(top5 / len(targets), 4),
            "false_reject_rate": round(bg_rej / len(targets), 4),
            "mean_correct_conf": round(float(np.mean(confs_ok)), 4) if confs_ok else 0.0,
            "mean_total_latency_ms": round(float(np.mean(lats_total)), 3),
            "mean_ort_latency_ms": round(float(np.mean(lats_ort)), 3),
            "p95_total_latency_ms": round(float(np.percentile(lats_total, 95)), 3),
        }
        print(
            f"  [{cond:<18}] top1={results[cond]['top1_pg_acc']*100:6.2f}% | "
            f"top5={results[cond]['top5_pg_acc']*100:6.2f}% | "
            f"f_rej={results[cond]['false_reject_rate']*100:5.1f}% | "
            f"conf={results[cond]['mean_correct_conf']:.4f} | "
            f"lat={results[cond]['mean_total_latency_ms']:.2f}ms (ort={results[cond]['mean_ort_latency_ms']:.2f}ms)",
            flush=True,
        )

    # Reject FPR check
    rej_preds = []
    for p, kind in reject_samples:
        wav = pad_or_crop_window(load_audio_16k_mono(p), WINDOW_SAMPLES, center=True)
        mel = compute_log_mel(wav, cmvn=True)[None, None, :, :].astype(np.float32)
        probs = softmax_1d(sess.run(None, {"log_mel": mel})[0][0])
        pred = int(np.argmax(probs))
        conf = float(probs[pred])
        rej_preds.append((kind, pred, conf, float(probs[0])))

    fpr_by_thr: dict[str, Any] = {}
    n_noi_total = max(1, sum(1 for _, kind in reject_samples if kind == "noise"))
    n_neg_total = max(1, sum(1 for _, kind in reject_samples if kind == "hard_neg"))
    for thr in (0.70, 0.80, 0.85, 0.90):
        n_all = sum(1 for _, pred, conf, _ in rej_preds if pred != 0 and conf >= thr)
        n_noi = sum(1 for k, pred, conf, _ in rej_preds if k == "noise" and pred != 0 and conf >= thr)
        n_neg = sum(1 for k, pred, conf, _ in rej_preds if k == "hard_neg" and pred != 0 and conf >= thr)
        fpr_by_thr[f"{thr:.2f}"] = {
            "overall_fpr": round(n_all / len(rej_preds), 4),
            "noise_fpr": round(n_noi / n_noi_total, 4),
            "hard_neg_fpr": round(n_neg / n_neg_total, 4),
        }
    rej_recall = round(sum(1 for _, pred, _, _ in rej_preds if pred == 0) / len(rej_preds), 4)
    print(f"  Reject recall (argmax==__BACKGROUND__): {rej_recall*100:.2f}%")
    for thr, vals in fpr_by_thr.items():
        print(f"    thr={thr}: overall_fpr={vals['overall_fpr']*100:5.1f}% (noise={vals['noise_fpr']*100:5.1f}%, hard_neg={vals['hard_neg_fpr']*100:5.1f}%)")

    baseline_cmp = json.loads(BASELINE_JSON.read_text(encoding="utf-8")) if BASELINE_JSON.is_file() else None
    report = {
        "onnx_path": str(ONNX_PATH),
        "onnx_size_mib": round(ONNX_PATH.stat().st_size / (1024 * 1024), 2),
        "providers": active_providers,
        "num_classes": labels_data["num_classes"],
        "conditions": results,
        "reject_recall_argmax": rej_recall,
        "reject_fpr_by_threshold": fpr_by_thr,
        "baseline_reference": baseline_cmp,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
