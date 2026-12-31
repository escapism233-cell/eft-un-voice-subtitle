from __future__ import annotations
import os

import csv
import json
import random
import re
import sqlite3
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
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
OUT_CSV = ROOT / "reports" / "confusion_top_pairs.csv"
OUT_JSON = ROOT / "reports" / "confusion_report.json"


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\u0400-\u04ff]+", " ", (s or "").lower()).strip()


def softmax_batch(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def classify_error(true_meta: dict[str, Any], pred_meta: dict[str, Any]) -> str:
    if pred_meta["class_idx"] == 0:
        return "false_reject"
    t_txt = norm_text(true_meta.get("en_text", ""))
    p_txt = norm_text(pred_meta.get("en_text", ""))
    if t_txt and p_txt:
        sim = SequenceMatcher(None, t_txt, p_txt).ratio()
        if sim >= 0.78:
            return "same_or_near_identical_text"
    t_tb = set((true_meta.get("tag_banks") or "").split(";")) - {""}
    p_tb = set((pred_meta.get("tag_banks") or "").split(";")) - {""}
    if t_tb and p_tb and (t_tb & p_tb):
        return "same_tagbank_similar_phrase"
    return "cross_phrase_misclassification"


def main() -> int:
    t0 = time.perf_counter()
    rng = random.Random(2026)
    np_rng = np.random.default_rng(2026)

    labels_data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels = labels_data["labels"]
    key_to_idx = {item["label_key"]: item["class_idx"] for item in labels}

    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    target_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT audio_id, clip_name, category, sub_source, tag_banks, en_text, phrase_group_id, file_path "
            "FROM audio_entries WHERE enabled_for_train=1 AND role='target' ORDER BY audio_id"
        )
    ]
    conn.close()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"])

    noise_paths = sorted(NOISE_ROOT.rglob("*.wav"))
    radio_static_paths = sorted((NOISE_ROOT / "radio_static").glob("*.wav"))
    neg_paths = sorted(NEG_ROOT.rglob("*.wav"))
    rng.shuffle(noise_paths)
    rng.shuffle(neg_paths)

    noise_wavs = [load_audio_16k_mono(p) for p in noise_paths[:200]]
    radio_wavs = [load_audio_16k_mono(p) for p in radio_static_paths]
    neg_wavs = [load_audio_16k_mono(p) for p in neg_paths[:200]]

    print(f"Running full confusion analysis on {len(target_rows)} targets x 3 conditions + 300 reject clips...", flush=True)

    target_wavs = [pad_or_crop_window(load_audio_16k_mono(ROOT / r["file_path"]), WINDOW_SAMPLES, center=True) for r in target_rows]
    target_y = [key_to_idx[r["phrase_group_id"] or r["audio_id"]] for r in target_rows]

    pair_counter: Counter[tuple[int, int, str]] = Counter()
    err_type_counter: Counter[str] = Counter()
    cond_summary: dict[str, Any] = {}
    false_alarms: list[dict[str, Any]] = []

    for cond in ("clean", "radio_filtered", "firefight_5dB_overlap"):
        mels = []
        for i, wav in enumerate(target_wavs):
            if cond == "clean":
                q = wav
            elif cond == "radio_filtered":
                bp = apply_radio_bandpass(wav)
                rn = radio_wavs[i % len(radio_wavs)] if radio_wavs else np.zeros_like(bp)
                q = mix_snr(bp, rn, 12.0, np_rng)
            else:
                q = mix_snr(wav, neg_wavs[i % len(neg_wavs)], 10.0, np_rng)
                q = mix_snr(q, noise_wavs[i % len(noise_wavs)], 5.0, np_rng)
            mels.append(compute_log_mel(q, cmvn=True))

        x = np.stack(mels)[:, None, :, :].astype(np.float32)
        preds = []
        confs = []
        for s in range(0, len(x), 128):
            probs = softmax_batch(sess.run(None, {"log_mel": x[s : s + 128]})[0])
            preds.extend(np.argmax(probs, axis=1).tolist())
            confs.extend(np.max(probs, axis=1).tolist())

        ok = 0
        cond_errs = Counter()
        for r, y_true, y_pred, conf in zip(target_rows, target_y, preds, confs):
            if y_pred == y_true:
                ok += 1
                continue
            et = classify_error(labels[y_true], labels[y_pred])
            cond_errs[et] += 1
            err_type_counter[et] += 1
            if y_pred != 0:
                pair_counter[(y_true, y_pred, et)] += 1

        cond_summary[cond] = {
            "n": len(target_rows),
            "top1_acc": round(ok / len(target_rows), 4),
            "errors": int(len(target_rows) - ok),
            "error_breakdown": dict(cond_errs),
        }
        print(f"  [{cond:<22}] acc={cond_summary[cond]['top1_acc']*100:6.2f}% | errs={cond_summary[cond]['errors']:>4} | {dict(cond_errs)}", flush=True)

    # 300 reject clips (150 noise + 150 hard_neg)
    rej_items = [(p, "noise") for p in noise_paths[:150]] + [(p, "hard_neg") for p in neg_paths[:150]]
    rej_mels = [compute_log_mel(pad_or_crop_window(load_audio_16k_mono(p), WINDOW_SAMPLES, center=True), cmvn=True) for p, _ in rej_items]
    rx = np.stack(rej_mels)[:, None, :, :].astype(np.float32)
    r_preds, r_confs = [], []
    for s in range(0, len(rx), 128):
        probs = softmax_batch(sess.run(None, {"log_mel": rx[s : s + 128]})[0])
        r_preds.extend(np.argmax(probs, axis=1).tolist())
        r_confs.extend(np.max(probs, axis=1).tolist())

    rej_ok = 0
    fa_085 = 0
    for (p, kind), pred, conf in zip(rej_items, r_preds, r_confs):
        if pred == 0:
            rej_ok += 1
        elif conf >= 0.85:
            fa_085 += 1
            false_alarms.append(
                {
                    "kind": kind,
                    "file": p.name,
                    "pred_label": labels[pred]["label_key"],
                    "pred_text": labels[pred].get("en_text", ""),
                    "conf": round(float(conf), 4),
                }
            )

    top_pairs = []
    for (yt, yp, et), cnt in pair_counter.most_common(40):
        mt = labels[yt]
        mp = labels[yp]
        top_pairs.append(
            {
                "count": cnt,
                "error_type": et,
                "true_label": mt["label_key"],
                "true_category": mt["category"],
                "true_tag_banks": mt.get("tag_banks", ""),
                "true_text": mt.get("en_text", ""),
                "pred_label": mp["label_key"],
                "pred_category": mp["category"],
                "pred_tag_banks": mp.get("tag_banks", ""),
                "pred_text": mp.get("en_text", ""),
            }
        )

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        cols = ["count", "error_type", "true_label", "true_category", "true_text", "pred_label", "pred_category", "pred_text", "true_tag_banks", "pred_tag_banks"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in top_pairs:
            writer.writerow(row)

    report = {
        "target_count": len(target_rows),
        "conditions": cond_summary,
        "overall_error_breakdown": dict(err_type_counter),
        "reject_test": {
            "n": len(rej_items),
            "argmax_reject_recall": round(rej_ok / len(rej_items), 4),
            "false_alarms_at_085": fa_085,
            "fpr_at_085": round(fa_085 / len(rej_items), 4),
            "false_alarm_samples": false_alarms[:20],
        },
        "top_confused_pairs": top_pairs[:30],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [reject_300            ] recall={report['reject_test']['argmax_reject_recall']*100:6.2f}% | fpr@0.85={report['reject_test']['fpr_at_085']*100:5.2f}% (fa={fa_085}/300)")
    print(f"Saved: {OUT_CSV} and {OUT_JSON} ({report['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
