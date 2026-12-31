from __future__ import annotations
import os

import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from scipy.signal import butter, sosfiltfilt

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import (  # noqa: E402
    SAMPLE_RATE,
    WINDOW_SAMPLES,
    compute_log_mel,
    load_audio_16k_mono,
    mix_snr,
    pad_or_crop_window,
)
from runtime.inference_engine import compute_active_rms  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
ZH_VAL_ROOT = ROOT / "data" / "val_zh_chat"
NOISE_ROOT = ROOT / "data" / "noise_pool"
V1_ONNX = ROOT / "models" / "backup_v1_pre_zh_aug" / "eft_voice_cls.onnx"
V2_ONNX = ROOT / "models" / "eft_voice_cls.onnx"
LABELS_PATH = ROOT / "models" / "labels.json"
OUT_JSON = ROOT / "reports" / "zh_anti_confusion_eval.json"
OUT_MD = ROOT / "reports" / "zh_anti_confusion_report.md"

_DIST_LP_2400 = butter(4, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
_VOIP_BP = butter(3, [200.0, 5600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")


def apply_lp(w: np.ndarray) -> np.ndarray:
    if len(w) < 32:
        return w.astype(np.float32, copy=True)
    return sosfiltfilt(_DIST_LP_2400, w.astype(np.float64)).astype(np.float32)


def apply_voip(w: np.ndarray, drive: float = 2.0) -> np.ndarray:
    if len(w) < 32:
        return w.astype(np.float32, copy=True)
    orig = float(np.sqrt(np.mean(np.square(w))))
    bp = sosfiltfilt(_VOIP_BP, w.astype(np.float64)).astype(np.float32)
    comp = np.tanh(bp * drive) / drive
    new = float(np.sqrt(np.mean(np.square(comp))))
    if orig > 1e-6 and new > 1e-6:
        comp *= orig / new
    return comp.astype(np.float32)


def softmax_batch(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=1, keepdims=True)


def run_ort_probs(sess: ort.InferenceSession, mels: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, float]:
    iname = sess.get_inputs()[0].name
    t0 = time.perf_counter()
    outs = []
    for s in range(0, len(mels), batch_size):
        outs.append(sess.run(None, {iname: mels[s : s + batch_size]})[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    logits = np.concatenate(outs, axis=0)
    return softmax_batch(logits), elapsed_ms / max(1, len(mels))


def make_session(onnx_path: Path, threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_model_on_subsets(
    name: str,
    onnx_path: Path,
    labels: list[dict[str, Any]],
    zh_samples: list[tuple[str, str, np.ndarray]],
    zh_amb_samples: list[tuple[str, str, np.ndarray]],
    zh_mels: np.ndarray,
    zh_amb_mels: np.ndarray,
    hi_meta: list[dict[str, Any]],
    hi_y: np.ndarray,
    hi_mels_6_18: np.ndarray,
    hi_mels_0_6: np.ndarray,
    hi_mels_quiet18: np.ndarray,
    hi_quiet_wavs: list[np.ndarray],
) -> dict[str, Any]:
    sess = make_session(onnx_path, threads=2)
    print(f"\n--- Evaluating {name}: {onnx_path.name} ({onnx_path.stat().st_size/(1024*1024):.2f} MiB) ---", flush=True)

    def _eval_zh_reject(probs: np.ndarray, meta_list: list[tuple[str, str, np.ndarray]], tag: str) -> dict[str, Any]:
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        bg_probs = probs[:, 0]
        n = len(meta_list)
        rej_recall = float(np.mean(preds == 0))
        fprs = {}
        for thr in (0.70, 0.80, 0.85, 0.90):
            fprs[f"{thr:.2f}"] = round(float(np.mean((preds != 0) & (confs >= thr))), 4)
        tg_mask = (preds != 0) & (confs >= 0.85) & (bg_probs < 0.25)
        tg_fpr = round(float(np.mean(tg_mask)), 4)

        by_src: dict[str, Any] = {}
        for src_name in sorted({s for s, _, _ in meta_list}):
            idxs = [i for i, (s, _, _) in enumerate(meta_list) if s == src_name]
            sub_p = preds[idxs]
            sub_c = confs[idxs]
            sub_b = bg_probs[idxs]
            by_src[src_name] = {
                "n": len(idxs),
                "reject_recall": round(float(np.mean(sub_p == 0)), 4),
                "fpr_085": round(float(np.mean((sub_p != 0) & (sub_c >= 0.85))), 4),
                "fpr_090": round(float(np.mean((sub_p != 0) & (sub_c >= 0.90))), 4),
                "tg_fpr_085": round(float(np.mean((sub_p != 0) & (sub_c >= 0.85) & (sub_b < 0.25))), 4),
            }

        # Detailed confusion breakdown for ALL false positives at conf >= 0.70 (and highlight >= 0.85 / < 1.5s)
        fa_070_by_cls: dict[int, dict[str, Any]] = {}
        fa_085_list: list[dict[str, Any]] = []
        for i, (src_name, fname, _) in enumerate(meta_list):
            p = int(preds[i])
            c = float(confs[i])
            if p != 0 and c >= 0.70:
                meta = labels[p]
                dur = float(meta.get("duration_sec", 2.0))
                rec = fa_070_by_cls.setdefault(
                    p,
                    {
                        "class_idx": p,
                        "label_key": meta["label_key"],
                        "category": meta["category"],
                        "sub_source": meta.get("sub_source", ""),
                        "priority": meta.get("priority", "low"),
                        "action_type": meta.get("action_type", "chatter"),
                        "duration_sec": round(dur, 2),
                        "is_short_lt_1_5s": dur < 1.5,
                        "en_text": meta.get("en_text", ""),
                        "zh_text": meta.get("zh_text", ""),
                        "count_070": 0,
                        "count_085": 0,
                        "count_090": 0,
                        "max_conf": 0.0,
                        "sources": Counter(),
                    },
                )
                rec["count_070"] += 1
                if c >= 0.85:
                    rec["count_085"] += 1
                    fa_085_list.append({"src": src_name, "file": fname, "label_key": meta["label_key"], "dur": round(dur, 2), "conf": round(c, 4), "zh_text": meta.get("zh_text", "")})
                if c >= 0.90:
                    rec["count_090"] += 1
                rec["max_conf"] = max(rec["max_conf"], round(c, 4))
                rec["sources"][src_name] += 1

        confused = sorted(
            [
                {**v, "sources": dict(v["sources"])}
                for v in fa_070_by_cls.values()
            ],
            key=lambda x: (-x["count_085"], -x["count_070"], -x["max_conf"]),
        )
        short_fa_085 = sum(v["count_085"] for v in confused if v["is_short_lt_1_5s"])
        total_fa_085 = sum(v["count_085"] for v in confused)
        short_fa_070 = sum(v["count_070"] for v in confused if v["is_short_lt_1_5s"])
        total_fa_070 = sum(v["count_070"] for v in confused)

        print(
            f"  [ZH-{tag:<10}] n={n} | rej_recall={rej_recall*100:5.2f}% | "
            f"fpr@0.85={fprs['0.85']*100:5.2f}% ({total_fa_085}/{n}, <1.5s={short_fa_085}) | "
            f"fpr@0.90={fprs['0.90']*100:5.2f}% | tg_fpr={tg_fpr*100:5.2f}%",
            flush=True,
        )
        return {
            "n": n,
            "reject_recall": round(rej_recall, 4),
            "fpr_by_threshold": fprs,
            "triggerguard_single_window_fpr_085": tg_fpr,
            "fa_085_count": total_fa_085,
            "fa_085_short_lt_1_5s": short_fa_085,
            "fa_070_count": total_fa_070,
            "fa_070_short_lt_1_5s": short_fa_070,
            "by_source": by_src,
            "confused_classes_070": confused,
            "fa_085_samples": fa_085_list[:20],
        }

    def _eval_high_mix(probs: np.ndarray, tag: str) -> dict[str, Any]:
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        top1 = float(np.mean(preds == hi_y))
        rec_085 = float(np.mean((preds == hi_y) & (confs >= 0.85)))
        f_rej = float(np.mean(preds == 0))
        by_act: dict[str, Any] = {}
        for act in ("prohibition", "command", "warning", "status"):
            idxs = [i for i, m in enumerate(hi_meta) if m["action_type"] == act]
            if idxs:
                by_act[act] = {
                    "n": len(idxs),
                    "top1_recall": round(float(np.mean(preds[idxs] == hi_y[idxs])), 4),
                    "recall_085": round(float(np.mean((preds[idxs] == hi_y[idxs]) & (confs[idxs] >= 0.85))), 4),
                    "false_reject_rate": round(float(np.mean(preds[idxs] == 0)), 4),
                }
        # Missed high-priority samples
        missed = []
        for i in range(len(hi_y)):
            if preds[i] != hi_y[i]:
                missed.append(
                    {
                        "clip_name": hi_meta[i]["clip_name"],
                        "action_type": hi_meta[i]["action_type"],
                        "duration_sec": round(hi_meta[i]["duration_sec"], 2),
                        "true_label": labels[int(hi_y[i])]["label_key"],
                        "pred_label": labels[int(preds[i])]["label_key"],
                        "pred_conf": round(float(confs[i]), 4),
                        "true_zh": hi_meta[i]["zh_text"],
                    }
                )
        print(
            f"  [HI-{tag:<14}] n={len(hi_y)} | top1={top1*100:5.2f}% | rec@0.85={rec_085*100:5.2f}% | f_rej={f_rej*100:5.2f}%",
            flush=True,
        )
        return {
            "n": len(hi_y),
            "top1_recall": round(top1, 4),
            "recall_085": round(rec_085, 4),
            "false_reject_rate": round(f_rej, 4),
            "by_action_type": by_act,
            "missed_samples": missed[:20],
        }

    p_zh, ms_zh = run_ort_probs(sess, zh_mels)
    p_zh_amb, _ = run_ort_probs(sess, zh_amb_mels)
    p_h1, ms_h1 = run_ort_probs(sess, hi_mels_6_18)
    p_h2, _ = run_ort_probs(sess, hi_mels_0_6)
    p_h3, _ = run_ort_probs(sess, hi_mels_quiet18)

    # Energy gate pass-through comparison on quiet distant (-18 dB) high-priority clips
    old_pass = sum(1 for w in hi_quiet_wavs if float(np.sqrt(np.mean(np.square(w)))) >= 0.004)
    new_pass = sum(
        1 for w in hi_quiet_wavs
        if max(float(np.sqrt(np.mean(np.square(w)))), compute_active_rms(w)) >= 0.0015
    )

    return {
        "model_path": str(onnx_path),
        "model_size_mib": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "ort_ms_per_window_batched": round(float((ms_zh + ms_h1) / 2.0), 3),
        "subset1_pure_lowvol_zh_chat": _eval_zh_reject(p_zh, zh_samples, "lowvol"),
        "subset1_lowvol_zh_chat_ambient12dB": _eval_zh_reject(p_zh_amb, zh_amb_samples, "low+amb12"),
        "subset2_un_high_plus_zh_6_18dB": _eval_high_mix(p_h1, "zh+6..18dB"),
        "subset2_un_high_plus_zh_0_6dB": _eval_high_mix(p_h2, "zh+0..6dB"),
        "subset2_un_high_quiet_distant_neg18dB": _eval_high_mix(p_h3, "quiet-18dB"),
        "energy_gate_quiet_neg18dB": {
            "n": len(hi_quiet_wavs),
            "old_gate_0004_window_rms_pass_rate": round(old_pass / len(hi_quiet_wavs), 4),
            "new_gate_00015_active_rms_pass_rate": round(new_pass / len(hi_quiet_wavs), 4),
        },
    }


def main() -> int:
    np_rng = np.random.default_rng(20261231)
    labels_data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    labels = labels_data["labels"]
    key_to_idx = {item["label_key"]: item["class_idx"] for item in labels}

    # Load ALL held-out unseen-speaker Chinese chat val clips
    zh_files = sorted(ZH_VAL_ROOT.rglob("*.wav"))
    if not zh_files:
        raise FileNotFoundError(f"No WAVs in {ZH_VAL_ROOT}")
    noise_files = sorted(NOISE_ROOT.rglob("*.wav"))
    noise_wavs = [load_audio_16k_mono(p) for p in noise_files[:120]]

    zh_samples: list[tuple[str, str, np.ndarray]] = []
    zh_amb_samples: list[tuple[str, str, np.ndarray]] = []
    zh_mels_list, zh_amb_mels_list = [], []
    zh_raw_wavs = []

    for i, p in enumerate(zh_files):
        src = p.parent.name  # magicdata / fleurs / gaming_tts
        raw = load_audio_16k_mono(p)
        zh_raw_wavs.append(raw)
        cw = pad_or_crop_window(raw, WINDOW_SAMPLES, center=True)
        # Apply VoIP compression/EQ (75%) + low-volume attenuation (-15 dB to -3 dB)
        zw = apply_voip(cw, drive=float(np_rng.uniform(1.6, 3.0))) if (i % 4 != 0) else cw.copy()
        att_db = float(np_rng.uniform(-15.0, -3.0))
        zw = zw * (10.0 ** (att_db / 20.0))
        zw = zw + np_rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
        zh_samples.append((src, p.name, zw))
        zh_mels_list.append(compute_log_mel(zw, cmvn=True))

        # Second view: low-vol Chinese chat + quiet Tarkov ambient floor (+12 dB SNR)
        zw_amb = mix_snr(zw, noise_wavs[i % len(noise_wavs)], 12.0, np_rng)
        zh_amb_samples.append((src, p.name, zw_amb))
        zh_amb_mels_list.append(compute_log_mel(zw_amb, cmvn=True))

    zh_mels = np.stack(zh_mels_list)[:, None, :, :].astype(np.float32)
    zh_amb_mels = np.stack(zh_amb_mels_list)[:, None, :, :].astype(np.float32)

    # Load ALL priority=high target clips (926 clips / 616 groups)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    hi_rows = [
        dict(r)
        for r in conn.execute(
            "SELECT audio_id, clip_name, phrase_group_id, category, action_type, priority, duration_sec, zh_text, file_path "
            "FROM audio_entries WHERE enabled_for_train=1 AND role='target' AND priority='high' ORDER BY audio_id"
        )
    ]
    conn.close()

    hi_meta = []
    hi_y_list = []
    m_6_18, m_0_6, m_q18 = [], [], []
    hi_quiet_wavs = []
    for i, r in enumerate(hi_rows):
        cls_idx = key_to_idx[r["phrase_group_id"]]
        hi_meta.append(r)
        hi_y_list.append(cls_idx)
        cw = pad_or_crop_window(load_audio_16k_mono(ROOT / r["file_path"]), WINDOW_SAMPLES, center=True)

        # Quiet extraction (-10 dB) + distance LP + unseen low-vol Chinese chat (+6 to +18 dB SNR)
        zh1 = apply_voip(pad_or_crop_window(zh_raw_wavs[i % len(zh_raw_wavs)], WINDOW_SAMPLES, center=True), drive=2.0)
        q1 = apply_lp(cw) * (10.0 ** (-10.0 / 20.0))
        q1 = mix_snr(q1, zh1, float(np_rng.uniform(6.0, 18.0)), np_rng)
        q1 = q1 + np_rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
        m_6_18.append(compute_log_mel(q1, cmvn=True))

        # Slightly louder teammate (-8 dB target + 0 to +6 dB SNR unseen Chinese chat)
        zh2 = apply_voip(pad_or_crop_window(zh_raw_wavs[(i + 53) % len(zh_raw_wavs)], WINDOW_SAMPLES, center=True), drive=2.2)
        q2 = cw * (10.0 ** (-8.0 / 20.0))
        q2 = mix_snr(q2, zh2, float(np_rng.uniform(0.0, 6.0)), np_rng)
        q2 = q2 + np_rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
        m_0_6.append(compute_log_mel(q2, cmvn=True))

        # Distant quiet extraction call (-18 dB + LP + tiny ambient floor)
        q3 = apply_lp(cw) * (10.0 ** (-18.0 / 20.0))
        q3 = q3 + np_rng.normal(0.0, 1.5e-4, size=WINDOW_SAMPLES).astype(np.float32)
        hi_quiet_wavs.append(q3)
        m_q18.append(compute_log_mel(q3, cmvn=True))

    hi_y = np.array(hi_y_list, dtype=np.int64)
    hi_mels_6_18 = np.stack(m_6_18)[:, None, :, :].astype(np.float32)
    hi_mels_0_6 = np.stack(m_0_6)[:, None, :, :].astype(np.float32)
    hi_mels_quiet18 = np.stack(m_q18)[:, None, :, :].astype(np.float32)

    print(f"Loaded val subsets: pure_lowvol_zh_chat={len(zh_files)} clips | priority=high targets={len(hi_rows)} clips", flush=True)

    res_v1 = (
        evaluate_model_on_subsets(
            "v1_baseline", V1_ONNX, labels, zh_samples, zh_amb_samples, zh_mels, zh_amb_mels,
            hi_meta, hi_y, hi_mels_6_18, hi_mels_0_6, hi_mels_quiet18, hi_quiet_wavs,
        )
        if V1_ONNX.is_file()
        else None
    )
    res_v2 = evaluate_model_on_subsets(
        "v2_zh_aug", V2_ONNX, labels, zh_samples, zh_amb_samples, zh_mels, zh_amb_mels,
        hi_meta, hi_y, hi_mels_6_18, hi_mels_0_6, hi_mels_quiet18, hi_quiet_wavs,
    )

    payload = {
        "zh_val_clip_count": len(zh_files),
        "high_target_clip_count": len(hi_rows),
        "v1_baseline": res_v1,
        "v2_zh_aug": res_v2,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build Markdown report
    def pct(v: float) -> str:
        return f"{v*100:.2f}%"

    lines = [
        "# 中文开黑抗混淆与撤离低音量评估报告（v1 vs v2 A/B）",
        "",
        f"- **未见说话人中文开黑验证集**：`{len(zh_files)}` 条（1.5–2.0s，MagicData + FLEURS + Edge-TTS 隔离说话人）",
        f"- **高优先级撤离/交战规则测试集**：`{len(hi_rows)}` 条（全量 `priority = high` 目标音频）",
        "",
        "## 1. 核心指标 A/B 对比",
        "| 评估项目 | v1 原模型 | v2 新模型（中文抗混淆+低音量） | 变化 |",
        "| --- | --- | --- | --- |",
    ]
    if res_v1:
        s1_a, s1_b = res_v1["subset1_pure_lowvol_zh_chat"], res_v2["subset1_pure_lowvol_zh_chat"]
        sa_a, sa_b = res_v1["subset1_lowvol_zh_chat_ambient12dB"], res_v2["subset1_lowvol_zh_chat_ambient12dB"]
        h1_a, h1_b = res_v1["subset2_un_high_plus_zh_6_18dB"], res_v2["subset2_un_high_plus_zh_6_18dB"]
        h2_a, h2_b = res_v1["subset2_un_high_plus_zh_0_6dB"], res_v2["subset2_un_high_plus_zh_0_6dB"]
        h3_a, h3_b = res_v1["subset2_un_high_quiet_distant_neg18dB"], res_v2["subset2_un_high_quiet_distant_neg18dB"]
        eg = res_v2["energy_gate_quiet_neg18dB"]
        lines.extend([
            f"| 模型体积 (MiB) | {res_v1['model_size_mib']} | {res_v2['model_size_mib']} | 无额外开销 |",
            f"| 纯低音量中文 Reject 召回率 | {pct(s1_a['reject_recall'])} | {pct(s1_b['reject_recall'])} | {(s1_b['reject_recall']-s1_a['reject_recall'])*100:+.2f}% |",
            f"| 纯低音量中文 误报率 FPR@0.85 | {pct(s1_a['fpr_by_threshold']['0.85'])} | {pct(s1_b['fpr_by_threshold']['0.85'])} | {(s1_b['fpr_by_threshold']['0.85']-s1_a['fpr_by_threshold']['0.85'])*100:+.2f}% |",
            f"| 纯低音量中文 误报率 FPR@0.90 | {pct(s1_a['fpr_by_threshold']['0.90'])} | {pct(s1_b['fpr_by_threshold']['0.90'])} | {(s1_b['fpr_by_threshold']['0.90']-s1_a['fpr_by_threshold']['0.90'])*100:+.2f}% |",
            f"| 纯低音量中文+底噪(+12dB) FPR@0.85 | {pct(sa_a['fpr_by_threshold']['0.85'])} | {pct(sa_b['fpr_by_threshold']['0.85'])} | {(sa_b['fpr_by_threshold']['0.85']-sa_a['fpr_by_threshold']['0.85'])*100:+.2f}% |",
            f"| UN高优+轻声中文(+6~+18dB) Top-1 召回 | {pct(h1_a['top1_recall'])} | {pct(h1_b['top1_recall'])} | {(h1_b['top1_recall']-h1_a['top1_recall'])*100:+.2f}% |",
            f"| UN高优+轻声中文(+6~+18dB) 召回@0.85 | {pct(h1_a['recall_085'])} | {pct(h1_b['recall_085'])} | {(h1_b['recall_085']-h1_a['recall_085'])*100:+.2f}% |",
            f"| UN高优+较大中文(0~+6dB) Top-1 召回 | {pct(h2_a['top1_recall'])} | {pct(h2_b['top1_recall'])} | {(h2_b['top1_recall']-h2_a['top1_recall'])*100:+.2f}% |",
            f"| UN高优+较大中文(0~+6dB) 召回@0.85 | {pct(h2_a['recall_085'])} | {pct(h2_b['recall_085'])} | {(h2_b['recall_085']-h2_a['recall_085'])*100:+.2f}% |",
            f"| 远距低音量(-18dB+LP) Top-1 召回 | {pct(h3_a['top1_recall'])} | {pct(h3_b['top1_recall'])} | {(h3_b['top1_recall']-h3_a['top1_recall'])*100:+.2f}% |",
            f"| -18dB 远距能量门限通过率 (旧0.004 vs 新0.0015+active) | {pct(eg['old_gate_0004_window_rms_pass_rate'])} | {pct(eg['new_gate_00015_active_rms_pass_rate'])} | {(eg['new_gate_00015_active_rms_pass_rate']-eg['old_gate_0004_window_rms_pass_rate'])*100:+.2f}% |",
        ])

    lines.extend(["", "## 2. v2 纯低音量中文集分来源表现", "| 来源 | 样本数 | Reject 召回 | FPR@0.85 | FPR@0.90 | TriggerGuard单窗FPR@0.85 |", "| --- | --- | --- | --- | --- | --- |"])
    for src_k, sv in res_v2["subset1_pure_lowvol_zh_chat"]["by_source"].items():
        lines.append(f"| `{src_k}` | {sv['n']} | {pct(sv['reject_recall'])} | {pct(sv['fpr_085'])} | {pct(sv['fpr_090'])} | {pct(sv['tg_fpr_085'])} |")

    lines.extend(["", "## 3. v2 UN高优+轻声中文 (+6~+18 dB) 分动作类型召回率", "| `action_type` | 样本数 | Top-1 召回 | 召回@0.85 | 误拒率 (`pred==0`) |", "| --- | --- | --- | --- | --- |"])
    for act_k, av in res_v2["subset2_un_high_plus_zh_6_18dB"]["by_action_type"].items():
        lines.append(f"| `{act_k}` | {av['n']} | {pct(av['top1_recall'])} | {pct(av['recall_085'])} | {pct(av['false_reject_rate'])} |")

    conf_list = res_v2["subset1_pure_lowvol_zh_chat"]["confused_classes_070"]
    lines.extend(["", "## 4. v2 纯低音量中文误报混淆明细（`conf >= 0.70`）"])
    if not conf_list:
        lines.append("- **零误报**：在 `conf >= 0.70` 阈值下无任何中文语音被误判为 UN/对讲机指令。")
    else:
        lines.extend(["| `label_key` | 类别/优先级 | 原长 (s) | <1.5s | 误报@0.70 | 误报@0.85 | 误报@0.90 | 最高置信度 | 中文译文 | 来源分布 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for c in conf_list[:30]:
            lines.append(
                f"| `{c['label_key']}` | `{c['category']}`/`{c['priority']}` | {c['duration_sec']:.2f} | "
                f"{'是' if c['is_short_lt_1_5s'] else '否'} | {c['count_070']} | {c['count_085']} | {c['count_090']} | "
                f"{c['max_conf']:.4f} | {c['zh_text']} | `{c['sources']}` |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved evaluation reports: {OUT_JSON} and {OUT_MD}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
