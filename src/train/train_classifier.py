from __future__ import annotations
import os

import argparse
import json
import math
import random
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import (  # noqa: E402
    SAMPLE_RATE,
    TARGET_FRAMES,
    WINDOW_SAMPLES,
    apply_radio_bandpass,
    compute_log_mel,
    load_audio_16k_mono,
    mix_snr,
    pad_or_crop_window,
)
from train.augment_gpu import GPUAugmentor, LogMelFrontend, verify_feature_parity  # noqa: E402
from train.models import build_model  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
NOISE_ROOT = ROOT / "data" / "noise_pool"
NEG_ROOT = ROOT / "data" / "hard_negatives"
ZH_TRAIN_ROOT = NEG_ROOT / "zh_chat_train"
ZH_VAL_ROOT = ROOT / "data" / "val_zh_chat"
ZH_REAL_TRAIN_ROOT = NEG_ROOT / "zh_real_train"
ZH_REAL_VAL_ROOT = ROOT / "data" / "val_zh_real" / "clips"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_DIR = ROOT / "experiments"

_DIST_LP_2400 = butter(4, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
_VOIP_BP_VAL = butter(3, [200.0, 5600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")


def apply_val_distance_lp(wav: np.ndarray) -> np.ndarray:
    if len(wav) < 32:
        return wav.astype(np.float32, copy=True)
    return sosfiltfilt(_DIST_LP_2400, wav.astype(np.float64)).astype(np.float32)


def apply_val_voip(wav: np.ndarray, drive: float = 2.0) -> np.ndarray:
    if len(wav) < 32:
        return wav.astype(np.float32, copy=True)
    orig_rms = float(np.sqrt(np.mean(np.square(wav))))
    bp = sosfiltfilt(_VOIP_BP_VAL, wav.astype(np.float64)).astype(np.float32)
    comp = np.tanh(bp * drive) / drive
    new_rms = float(np.sqrt(np.mean(np.square(comp))))
    if orig_rms > 1e-6 and new_rms > 1e-6:
        comp *= orig_rms / new_rms
    return comp.astype(np.float32)


def sample_window_np(wav: np.ndarray, rng: np.random.Generator, allow_speed: bool = True) -> np.ndarray:
    x = wav
    if allow_speed and rng.random() < 0.50 and len(x) >= int(SAMPLE_RATE * 0.25):
        speed = float(rng.uniform(0.95, 1.05))
        new_len = max(160, int(round(len(x) / speed)))
        idx = np.linspace(0, len(x) - 1, new_len, dtype=np.float32)
        x = np.interp(idx, np.arange(len(x), dtype=np.float32), x).astype(np.float32)

    n = len(x)
    out = np.zeros(WINDOW_SAMPLES, dtype=np.float32)
    if n >= WINDOW_SAMPLES:
        max_start = n - WINDOW_SAMPLES
        best = None
        best_e = -1.0
        for _ in range(3):
            s = int(rng.integers(0, max_start + 1))
            seg = x[s : s + WINDOW_SAMPLES]
            e = float(np.mean(seg * seg))
            if e > best_e:
                best_e = e
                best = seg
        return best.copy()
    slack = WINDOW_SAMPLES - n
    pad_left = int(rng.integers(0, slack + 1))
    out[pad_left : pad_left + n] = x
    return out


def sample_noise_slice(bank: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    arr = bank[int(rng.integers(0, len(bank)))]
    if len(arr) >= WINDOW_SAMPLES:
        s = int(rng.integers(0, len(arr) - WINDOW_SAMPLES + 1))
        return arr[s : s + WINDOW_SAMPLES].copy()
    reps = int(math.ceil(WINDOW_SAMPLES / max(1, len(arr))))
    tiled = np.tile(arr, reps)
    if len(tiled) > WINDOW_SAMPLES:
        s = int(rng.integers(0, len(tiled) - WINDOW_SAMPLES + 1))
        return tiled[s : s + WINDOW_SAMPLES].copy()
    return tiled[:WINDOW_SAMPLES].copy()


def splice_click(wav: np.ndarray, clicks: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    if not clicks or rng.random() >= 0.20:
        return wav
    c = clicks[int(rng.integers(0, len(clicks)))]
    if len(c) >= WINDOW_SAMPLES // 2:
        return wav
    out = wav.copy()
    scale = float(rng.uniform(0.3, 0.8))
    if rng.random() < 0.5:
        out[: len(c)] = np.clip(out[: len(c)] + c * scale, -1.0, 1.0)
    else:
        out[-len(c) :] = np.clip(out[-len(c) :] + c * scale, -1.0, 1.0)
    return out


def make_pink_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(length).astype(np.float32)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(length, d=1.0 / SAMPLE_RATE)
    spec /= np.sqrt(np.maximum(freqs, 1.0))
    pink = np.fft.irfft(spec, n=length).astype(np.float32)
    rms = float(np.sqrt(np.mean(pink * pink)))
    if rms > 1e-6:
        pink /= rms
    return pink * float(rng.uniform(0.005, 0.15))


def build_label_map(label_mode: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    db_cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
    has_cal = {"action_type", "priority", "needs_manual_review"}.issubset(db_cols)
    cal_sel = (
        ", COALESCE(action_type,'') AS action_type, COALESCE(priority,'') AS priority, "
        "COALESCE(needs_manual_review,0) AS needs_manual_review"
        if has_cal
        else ", 'chatter' AS action_type, 'low' AS priority, 0 AS needs_manual_review"
    )
    rows = [
        dict(r)
        for r in conn.execute(
            "SELECT audio_id, clip_name, category, sub_source, tag_banks, lang_hint, detected_lang, "
            f"en_text, zh_text, phrase_group_id, file_path, duration_sec{cal_sel} "
            "FROM audio_entries WHERE enabled_for_train=1 AND role='target' ORDER BY category, audio_id"
        )
    ]
    conn.close()

    labels: list[dict[str, Any]] = [
        {
            "class_idx": 0,
            "label_key": "__BACKGROUND__",
            "category": "background",
            "sub_source": "reject",
            "en_text": "",
            "zh_text": "",
            "action_type": "chatter",
            "priority": "low",
            "needs_manual_review": False,
            "duration_sec": 2.0,
            "sample_audio_ids": [],
        }
    ]
    key_to_idx: dict[str, int] = {"__BACKGROUND__": 0}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        key = r["phrase_group_id"] if (label_mode == "phrase_group" and r["phrase_group_id"]) else r["audio_id"]
        grouped[key].append(r)

    for key in sorted(grouped.keys()):
        members = grouped[key]
        rep = next((m for m in members if (m.get("zh_text") or "").strip()), members[0])
        idx = len(labels)
        key_to_idx[key] = idx
        min_dur = min(float(m.get("duration_sec") or 2.0) for m in members)
        max_dur = max(float(m.get("duration_sec") or 2.0) for m in members)
        labels.append(
            {
                "class_idx": idx,
                "label_key": key,
                "category": rep["category"],
                "sub_source": rep["sub_source"],
                "tag_banks": rep["tag_banks"],
                "lang": rep["detected_lang"] or rep["lang_hint"],
                "en_text": rep["en_text"],
                "zh_text": rep["zh_text"],
                "action_type": rep.get("action_type") or "chatter",
                "priority": rep.get("priority") or "low",
                "needs_manual_review": any(bool(int(m.get("needs_manual_review") or 0)) for m in members),
                "duration_sec": round(min_dur, 4),
                "max_duration_sec": round(max_dur, 4),
                "clip_count": len(members),
                "sample_audio_ids": [m["audio_id"] for m in members],
            }
        )
    return labels, key_to_idx


def load_training_pools(
    label_mode: str,
    key_to_idx: dict[str, int],
) -> tuple[
    list[tuple[np.ndarray, int, str, str]],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    db_cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
    prio_sel = ", COALESCE(priority,'low') AS priority" if "priority" in db_cols else ", 'low' AS priority"
    rows = [
        dict(r)
        for r in conn.execute(
            f"SELECT audio_id, clip_name, phrase_group_id, file_path, category{prio_sel} "
            "FROM audio_entries WHERE enabled_for_train=1 AND role='target' ORDER BY audio_id"
        )
    ]
    conn.close()

    targets: list[tuple[np.ndarray, int, str, str]] = []
    radio_clicks: list[np.ndarray] = []
    for r in rows:
        a16 = load_audio_16k_mono(ROOT / r["file_path"])
        key = r["phrase_group_id"] if (label_mode == "phrase_group" and r["phrase_group_id"]) else r["audio_id"]
        cls_idx = key_to_idx[key]
        targets.append((a16, cls_idx, r["audio_id"], r["priority"]))
        if r["clip_name"].lower() in {"radio_click_start", "radio_click_end", "item_baofeng", "keeper_transmit_radio"}:
            radio_clicks.append(a16)

    noise_bank = [load_audio_16k_mono(p) for p in sorted(NOISE_ROOT.rglob("*.wav"))]
    radio_static_bank = [load_audio_16k_mono(p) for p in sorted((NOISE_ROOT / "radio_static").glob("*.wav"))]

    # Explicitly exclude zh_chat_train and zh_real_train from hard_neg_bank to keep exact sampling weights!
    zh_train_resolved = ZH_TRAIN_ROOT.resolve()
    zh_real_train_resolved = ZH_REAL_TRAIN_ROOT.resolve()
    hard_neg_bank: list[np.ndarray] = []
    for p in sorted(NEG_ROOT.rglob("*.wav")):
        rp = p.resolve()
        if zh_train_resolved in rp.parents or zh_real_train_resolved in rp.parents:
            continue
        hard_neg_bank.append(load_audio_16k_mono(p))

    zh_train_bank = [load_audio_16k_mono(p) for p in sorted(ZH_TRAIN_ROOT.rglob("*.wav"))] if ZH_TRAIN_ROOT.is_dir() else []
    zh_val_bank = [load_audio_16k_mono(p) for p in sorted(ZH_VAL_ROOT.rglob("*.wav"))] if ZH_VAL_ROOT.is_dir() else []
    zh_real_train_bank = [load_audio_16k_mono(p) for p in sorted(ZH_REAL_TRAIN_ROOT.rglob("*.wav"))] if ZH_REAL_TRAIN_ROOT.is_dir() else []
    zh_real_val_bank = [load_audio_16k_mono(p) for p in sorted(ZH_REAL_VAL_ROOT.rglob("*.wav"))] if ZH_REAL_VAL_ROOT.is_dir() else []
    return (
        targets, noise_bank, radio_static_bank, radio_clicks, hard_neg_bank,
        zh_train_bank, zh_val_bank, zh_real_train_bank, zh_real_val_bank,
    )


def build_val_set(
    targets: list[tuple[np.ndarray, int, str, str]],
    noise_bank: list[np.ndarray],
    radio_static_bank: list[np.ndarray],
    hard_neg_bank: list[np.ndarray],
    zh_val_bank: list[np.ndarray],
    seed: int = 999,
    split_class_idxs: set[int] | None = None,
    zh_real_val_bank: list[np.ndarray] | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Fixed deterministic validation set incl. UN+low-vol Chinese chat & pure low-vol Chinese chat."""
    rng = np.random.default_rng(seed)
    t_idxs = rng.choice(len(targets), size=min(120, len(targets)), replace=False)
    high_idxs = [i for i, t in enumerate(targets) if t[3] == "high"]
    hi_pick = rng.choice(high_idxs, size=min(120, len(high_idxs)), replace=False) if high_idxs else t_idxs

    mels: list[np.ndarray] = []
    ys: list[int] = []
    kinds: list[str] = []

    for i, ti in enumerate(t_idxs):
        wav, cls_idx, _, _ = targets[int(ti)]
        cw = pad_or_crop_window(wav, WINDOW_SAMPLES, center=True)
        mels.append(compute_log_mel(cw, cmvn=True))
        ys.append(cls_idx)
        kinds.append("clean")

        rw = apply_radio_bandpass(cw)
        if radio_static_bank:
            rw = mix_snr(rw, radio_static_bank[i % len(radio_static_bank)], 12.0, rng)
        mels.append(compute_log_mel(rw, cmvn=True))
        ys.append(cls_idx)
        kinds.append("radio")

        nw = mix_snr(cw, noise_bank[i % len(noise_bank)], 5.0, rng)
        mels.append(compute_log_mel(nw, cmvn=True))
        ys.append(cls_idx)
        kinds.append("noise5dB")

    # Held-out UN priority=high + distance LP (-10 dB) + unseen low-vol Chinese chat (+6 to +15 dB SNR)
    if zh_val_bank:
        for i, ti in enumerate(hi_pick):
            wav, cls_idx, _, _ = targets[int(ti)]
            cw = pad_or_crop_window(wav, WINDOW_SAMPLES, center=True)
            cw = apply_val_distance_lp(cw) * (10.0 ** (-10.0 / 20.0))
            zh = apply_val_voip(sample_noise_slice(zh_val_bank, rng), drive=2.0)
            mix = mix_snr(cw, zh, float(rng.uniform(6.0, 15.0)), rng)
            mix = mix + rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
            mels.append(compute_log_mel(mix, cmvn=True))
            ys.append(cls_idx)
            kinds.append("un_zh_high")

    # 90 pure Tarkov noise + 90 non-zh hard negatives
    for j in range(90):
        nw = sample_noise_slice(noise_bank, rng)
        mels.append(compute_log_mel(nw, cmvn=True))
        ys.append(0)
        kinds.append("rej_noise")
    for j in range(90):
        hw = sample_noise_slice(hard_neg_bank, rng)
        if j % 2 == 0:
            hw = apply_radio_bandpass(hw)
        if j % 3 == 0:
            hw = mix_snr(hw, sample_noise_slice(noise_bank, rng), float(rng.uniform(3.0, 15.0)), rng)
        mels.append(compute_log_mel(hw, cmvn=True))
        ys.append(0)
        kinds.append("rej_hard")

    # 150 unseen pure low-volume Chinese Discord/KOOK voice-chat clips (-15 to -3 dB)
    if zh_val_bank:
        for j in range(min(150, len(zh_val_bank))):
            zw = sample_noise_slice(zh_val_bank, rng)
            if j % 3 != 0:
                zw = apply_val_voip(zw, drive=float(rng.uniform(1.6, 3.0)))
            zw = zw * (10.0 ** (float(rng.uniform(-15.0, -3.0)) / 20.0))
            zw = zw + rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
            mels.append(compute_log_mel(zw, cmvn=True))
            ys.append(0)
            kinds.append("rej_zh_low")

    # Held-out real human Chinese val subsets (loud/equal SNR -4..+4 dB + pure real Chinese rejects)
    if zh_real_val_bank:
        for i, ti in enumerate(hi_pick):
            wav, cls_idx, _, _ = targets[int(ti)]
            cw = pad_or_crop_window(wav, WINDOW_SAMPLES, center=True)
            cw = apply_val_distance_lp(cw) * (10.0 ** (-10.0 / 20.0))
            zr = sample_noise_slice(zh_real_val_bank, rng)
            mix = mix_snr(cw, zr, float(rng.uniform(-4.0, 4.0)), rng)
            mix = mix + rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
            mels.append(compute_log_mel(mix, cmvn=True))
            ys.append(cls_idx)
            kinds.append("un_zh_real_hard")
        for j in range(min(120, len(zh_real_val_bank))):
            zr = sample_noise_slice(zh_real_val_bank, rng)
            att = float(rng.uniform(-3.0, 0.0)) if (j % 2 == 0) else float(rng.uniform(-15.0, -3.0))
            zr = zr * (10.0 ** (att / 20.0))
            zr = zr + rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
            mels.append(compute_log_mel(zr, cmvn=True))
            ys.append(0)
            kinds.append("rej_zh_real")

    # Deterministic split-group validation views (clean + radio + noise5dB + distant UN + unseen zh chat)
    if split_class_idxs:
        split_items = [t for t in targets if t[1] in split_class_idxs]
        for i, (wav, cls_idx, _, _) in enumerate(split_items):
            cw = pad_or_crop_window(wav, WINDOW_SAMPLES, center=True)
            mels.append(compute_log_mel(cw, cmvn=True))
            ys.append(cls_idx)
            kinds.append("split_clean")

            rw = apply_radio_bandpass(cw)
            if radio_static_bank:
                rw = mix_snr(rw, radio_static_bank[i % len(radio_static_bank)], 12.0, rng)
            mels.append(compute_log_mel(rw, cmvn=True))
            ys.append(cls_idx)
            kinds.append("split_radio")

            nw = mix_snr(cw, noise_bank[i % len(noise_bank)], 5.0, rng)
            mels.append(compute_log_mel(nw, cmvn=True))
            ys.append(cls_idx)
            kinds.append("split_noise5dB")

            if zh_val_bank:
                dw = apply_val_distance_lp(cw) * (10.0 ** (-10.0 / 20.0))
                zh = apply_val_voip(sample_noise_slice(zh_val_bank, rng), drive=2.0)
                mix = mix_snr(dw, zh, float(rng.uniform(6.0, 15.0)), rng)
                mix = mix + rng.normal(0.0, 2e-4, size=WINDOW_SAMPLES).astype(np.float32)
                mels.append(compute_log_mel(mix, cmvn=True))
                ys.append(cls_idx)
                kinds.append("split_un_zh")

    x = torch.from_numpy(np.stack(mels)[:, None, :, :].astype(np.float32))
    return x, np.array(ys, dtype=np.int64), np.array(kinds)


def parse_split_parents(spec: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --split-parents entry (expected child=parent): {item}")
        child, parent = item.split("=", 1)
        child, parent = child.strip(), parent.strip()
        if not child or not parent:
            raise ValueError(f"Invalid --split-parents entry: {item}")
        out[child] = parent
    return out


def warm_start_tc_resnet14(
    model: nn.Module,
    init_ckpt_path: Path,
    init_labels_path: Path,
    key_to_idx: dict[str, int],
    split_parents: dict[str, str],
    seed: int = 42,
) -> dict[str, int]:
    """Remap backbone + classifier rows by label_key and seed split child rows from parents."""
    old_ckpt = torch.load(str(init_ckpt_path), map_location="cpu", weights_only=True)
    old_sd = old_ckpt["state_dict"]
    old_meta = json.loads(init_labels_path.read_text(encoding="utf-8"))
    old_key_to_idx = {str(x["label_key"]): int(x["class_idx"]) for x in old_meta["labels"]}

    old_keys = set(old_key_to_idx.keys())
    new_keys = set(key_to_idx.keys())
    removed = old_keys - new_keys
    added = new_keys - old_keys
    if removed:
        raise RuntimeError(f"Warm-start abort: removed label keys detected: {sorted(removed)}")
    if added != set(split_parents.keys()):
        raise RuntimeError(f"Warm-start abort: added keys {sorted(added)} != --split-parents {sorted(split_parents.keys())}")
    for child_k, parent_k in split_parents.items():
        if parent_k not in old_key_to_idx:
            raise RuntimeError(f"Warm-start abort: parent key {parent_k} for {child_k} missing in old labels")

    filtered_sd = {k: v for k, v in old_sd.items() if k not in {"head.4.weight", "head.4.bias"}}
    missing, unexpected = model.load_state_dict(filtered_sd, strict=False)
    if set(missing) != {"head.4.weight", "head.4.bias"} or list(unexpected):
        raise RuntimeError(f"Warm-start state_dict mismatch: missing={missing}, unexpected={unexpected}")

    old_w = old_sd["head.4.weight"].float()
    old_b = old_sd["head.4.bias"].float()
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 1007)

    with torch.no_grad():
        head_w = model.head[4].weight
        head_b = model.head[4].bias
        for k, new_i in key_to_idx.items():
            if k in old_key_to_idx:
                old_i = old_key_to_idx[k]
                head_w[new_i].copy_(old_w[old_i].to(head_w.device, dtype=head_w.dtype))
                head_b[new_i].copy_(old_b[old_i].to(head_b.device, dtype=head_b.dtype))
        for child_k, parent_k in split_parents.items():
            pi = old_key_to_idx[parent_k]
            ci = key_to_idx[child_k]
            pw = old_w[pi]
            p_std = float(pw.std().item())
            noise = torch.randn(pw.shape, generator=gen, dtype=pw.dtype) * (0.01 * max(p_std, 1e-6))
            head_w[ci].copy_((pw + noise).to(head_w.device, dtype=head_w.dtype))
            head_b[ci].copy_(old_b[pi].to(head_b.device, dtype=head_b.dtype))

    return {"preserved": len(old_keys), "added": len(added), "removed": len(removed)}


@torch.no_grad()
def evaluate_val(model: nn.Module, val_x: torch.Tensor, val_y: np.ndarray, val_kinds: np.ndarray, device: str) -> dict[str, float]:
    model.eval()
    logits_list = []
    for s in range(0, len(val_x), 128):
        bx = val_x[s : s + 128].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits_list.append(model(bx).float().cpu())
    logits = torch.cat(logits_list, dim=0)
    probs = F.softmax(logits, dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)

    out: dict[str, float] = {}
    for k in ("clean", "radio", "noise5dB", "un_zh_high"):
        m = val_kinds == k
        if np.any(m):
            out[f"{k}_acc"] = round(float(np.mean(preds[m] == val_y[m])), 4)
        else:
            out[f"{k}_acc"] = 0.0

    rm = (val_kinds == "rej_noise") | (val_kinds == "rej_hard")
    out["rej_recall"] = round(float(np.mean(preds[rm] == 0)), 4)
    out["rej_fpr_085"] = round(float(np.mean((preds[rm] != 0) & (confs[rm] >= 0.85))), 4)

    zm = val_kinds == "rej_zh_low"
    if np.any(zm):
        out["zh_recall"] = round(float(np.mean(preds[zm] == 0)), 4)
        out["zh_fpr_085"] = round(float(np.mean((preds[zm] != 0) & (confs[zm] >= 0.85))), 4)
    else:
        out["zh_recall"] = out["rej_recall"]
        out["zh_fpr_085"] = out["rej_fpr_085"]

    scm = val_kinds == "split_clean"
    sam = np.isin(val_kinds, ["split_clean", "split_radio", "split_noise5dB", "split_un_zh"])
    if np.any(scm):
        out["split_clean_acc"] = round(float(np.mean(preds[scm] == val_y[scm])), 4)
    if np.any(sam):
        out["split_aug_acc"] = round(float(np.mean(preds[sam] == val_y[sam])), 4)

    uzr = val_kinds == "un_zh_real_hard"
    rzr = val_kinds == "rej_zh_real"
    if np.any(uzr) and np.any(rzr):
        out["un_zr_acc"] = round(float(np.mean(preds[uzr] == val_y[uzr])), 4)
        out["zr_recall"] = round(float(np.mean(preds[rzr] == 0)), 4)
        out["zr_fpr_085"] = round(float(np.mean((preds[rzr] != 0) & (confs[rzr] >= 0.85))), 4)
        out["score"] = round(
            0.14 * out["clean_acc"]
            + 0.14 * out["radio_acc"]
            + 0.14 * out["noise5dB_acc"]
            + 0.18 * out["un_zh_high_acc"]
            + 0.18 * out["un_zr_acc"]
            + 0.08 * out["rej_recall"]
            + 0.07 * (1.0 - out["zh_fpr_085"])
            + 0.07 * (1.0 - out["zr_fpr_085"]),
            4,
        )
    else:
        out["score"] = round(
            0.18 * out["clean_acc"]
            + 0.20 * out["radio_acc"]
            + 0.20 * out["noise5dB_acc"]
            + 0.22 * out["un_zh_high_acc"]
            + 0.10 * out["rej_recall"]
            + 0.10 * (1.0 - out["zh_fpr_085"]),
            4,
        )
    return out


def export_and_verify_onnx(model: nn.Module, onnx_path: Path) -> float:
    model.eval()
    model_cpu = model.to("cpu")
    dummy = torch.randn(1, 1, 64, TARGET_FRAMES, dtype=torch.float32)

    if onnx_path.exists():
        onnx_path.unlink()
    data_sidecar = onnx_path.with_suffix(".onnx.data")
    if data_sidecar.exists():
        data_sidecar.unlink()

    torch.onnx.export(
        model_cpu,
        dummy,
        str(onnx_path),
        input_names=["log_mel"],
        output_names=["logits"],
        dynamic_axes={"log_mel": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    checker_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(checker_model)

    with torch.no_grad():
        pt_out = model_cpu(dummy).numpy()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"log_mel": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff >= 1e-2:
        raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_diff}")
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"ONNX exported & verified: {onnx_path} | {size_mb:.2f} MiB | opset=17 | max_abs_diff={max_diff:.6f}", flush=True)
    return max_diff


def build_sanitized_history_payload(
    *,
    arch: str,
    version: str,
    label_mode: str,
    num_classes: int,
    warm_info: dict[str, int] | None,
    split_parents: dict[str, str],
    zh_mix_prob: float,
    real_zh_prob: float,
    neg_snr_prob: float,
    zh_tts_train_cnt: int,
    zh_tts_val_cnt: int,
    zh_real_train_cnt: int,
    zh_real_val_cnt: int,
    best_epoch: int,
    best_val: dict[str, float],
    onnx_max_abs_diff: float,
    total_elapsed_sec: float,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    """Explicit allowlist with zero absolute local paths and zero game phrase IDs."""
    return {
        "arch": arch,
        "version": version,
        "label_mode": label_mode,
        "num_classes": num_classes,
        "warm_start": warm_info,
        "split_group_count": len(split_parents),
        "zh_mix_prob": zh_mix_prob,
        "real_zh_prob": real_zh_prob,
        "neg_snr_prob": neg_snr_prob,
        "zh_chat_train_clips": zh_tts_train_cnt,
        "zh_chat_val_clips": zh_tts_val_cnt,
        "zh_real_train_clips": zh_real_train_cnt,
        "zh_real_val_clips": zh_real_val_cnt,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "onnx_max_abs_diff": onnx_max_abs_diff,
        "total_elapsed_sec": round(total_elapsed_sec, 2),
        "history": history,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="tc_resnet14", choices=["tc_resnet14", "mobilenetv3_small"])
    parser.add_argument("--label-mode", default="phrase_group", choices=["phrase_group", "audio_id"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--views-per-clip", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--zh-mix-prob", type=float, default=0.35)
    parser.add_argument("--real-zh-prob", type=float, default=0.0)
    parser.add_argument("--neg-snr-prob", type=float, default=0.0)
    parser.add_argument("--init-ckpt", default="")
    parser.add_argument("--init-labels", default="")
    parser.add_argument("--split-parents", default="")
    parser.add_argument("--history-tag", default="v2_zh")
    args = parser.parse_args()

    split_parents = parse_split_parents(args.split_parents)
    use_warm_start = bool(args.init_ckpt or args.init_labels)
    if use_warm_start and not (args.init_ckpt and args.init_labels):
        raise ValueError("Both --init-ckpt and --init-labels must be provided together.")
    if use_warm_start and args.arch != "tc_resnet14":
        raise ValueError("Warm-start remapping is currently implemented for tc_resnet14 only.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mode_tag = f"warm-start({args.history_tag})" if use_warm_start else "v2 (zh-chat anti-confusion + quiet extraction)"
    print(f"=== TRAIN {args.arch} {mode_tag} | epochs={args.epochs} | lr={args.lr} | device={device} ===", flush=True)

    diff = verify_feature_parity(device)
    print(f"LogMel feature parity verified (PyTorch vs NumPy max_abs_diff={diff:.2e})", flush=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    labels, key_to_idx = build_label_map(args.label_mode)
    num_classes = len(labels)
    (
        targets, noise_bank, radio_static_bank, radio_clicks, hard_neg_bank,
        zh_train_bank, zh_val_bank, zh_real_train_bank, zh_real_val_bank,
    ) = load_training_pools(args.label_mode, key_to_idx)
    print(
        f"Loaded pools: classes={num_classes} | target_clips={len(targets)} | noise={len(noise_bank)} | "
        f"radio_static={len(radio_static_bank)} | hard_neg(non-zh)={len(hard_neg_bank)} | "
        f"zh_tts={len(zh_train_bank)}/{len(zh_val_bank)} | zh_real={len(zh_real_train_bank)}/{len(zh_real_val_bank)}",
        flush=True,
    )
    if not zh_train_bank or not zh_val_bank:
        raise RuntimeError("Missing zh_chat_train or val_zh_chat corpus. Run build_zh_chat_negatives.py first.")
    use_real_zh = (args.real_zh_prob > 0.0 and len(zh_real_train_bank) > 0)

    import os
    import shutil
    from runtime.inference_engine import compute_labels_sha256

    labels_payload = {
        "arch": args.arch,
        "label_mode": args.label_mode,
        "num_classes": num_classes,
        "labels_sha256": compute_labels_sha256(labels),
        "labels": labels,
    }
    labels_path = MODELS_DIR / ("labels.json" if args.arch == "tc_resnet14" else f"labels_{args.arch}.json")
    staging_dir = MODELS_DIR / f".staging_{args.arch}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    # Defer publishing labels.json until ONNX export & verification succeed!

    split_class_idxs = {key_to_idx[k] for k in (set(split_parents.keys()) | set(split_parents.values()))} if split_parents else None
    val_x, val_y, val_kinds = build_val_set(
        targets, noise_bank, radio_static_bank, hard_neg_bank, zh_val_bank,
        split_class_idxs=split_class_idxs,
        zh_real_val_bank=zh_real_val_bank if use_real_zh else None,
    )
    frontend = LogMelFrontend().to(device)
    augmentor = GPUAugmentor(radio_static_bank, radio_clicks).to(device)
    model = build_model(args.arch, num_classes).to(device)

    warm_info: dict[str, int] | None = None
    if use_warm_start:
        warm_info = warm_start_tc_resnet14(
            model, Path(args.init_ckpt), Path(args.init_labels), key_to_idx, split_parents, seed=args.seed
        )
        print(
            f"Warm-start loaded from {args.init_ckpt} | preserved={warm_info['preserved']} "
            f"added={warm_info['added']} removed={warm_info['removed']} | split_eval_classes={len(split_class_idxs or ())}",
            flush=True,
        )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,} (~{n_params * 4 / (1024*1024):.2f} MiB FP32)", flush=True)

    n_target_samples = len(targets) * args.views_per_clip
    n_bg_samples = int(round(n_target_samples * 0.36))  # ~26.5% background/reject class per epoch
    steps_per_epoch = math.ceil((n_target_samples + n_bg_samples) / args.batch_size)
    print(f"Epoch plan: target_views={n_target_samples}, bg_views={n_bg_samples}, steps/epoch={steps_per_epoch}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        total_steps=args.epochs * steps_per_epoch,
        pct_start=0.10,
        div_factor=5.0 if use_warm_start else 10.0,
        final_div_factor=50.0 if use_warm_start else 100.0,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    rng = np.random.default_rng(args.seed)
    best_score = -1.0
    best_split_ok = False
    best_ckpt = MODELS_DIR / f"{args.arch}_best.pt"
    staged_ckpt = staging_dir / f"{args.arch}_best.pt"
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    target_count = len(targets)
    static_count = len(radio_static_bank)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t_order = np.repeat(np.arange(target_count, dtype=np.int32), args.views_per_clip)
        bg_order = np.full(n_bg_samples, -1, dtype=np.int32)
        order = np.concatenate([t_order, bg_order])
        rng.shuffle(order)

        ep_loss = 0.0
        ep_ok = 0
        ep_n = 0

        for s in range(0, len(order), args.batch_size):
            batch_ids = order[s : s + args.batch_size]
            B = len(batch_ids)
            if B == 1:
                continue  # Guard BatchNorm1d against singleton trailing batch
            wavs_np = np.zeros((B, WINDOW_SAMPLES), dtype=np.float32)
            labels_np = np.zeros(B, dtype=np.int64)
            is_target_np = np.zeros(B, dtype=bool)
            is_zh_neg_np = np.zeros(B, dtype=bool)
            bg_noise_np = np.zeros((B, WINDOW_SAMPLES), dtype=np.float32)
            has_bg_noise_np = np.zeros(B, dtype=bool)
            snr_np = np.full(B, 10.0, dtype=np.float32)
            ov_np = np.zeros((B, WINDOW_SAMPLES), dtype=np.float32)
            has_ov_np = np.zeros(B, dtype=bool)
            ov_rel_np = np.full(B, 10.0, dtype=np.float32)
            zh_bg_np = np.zeros((B, WINDOW_SAMPLES), dtype=np.float32)
            has_zh_bg_np = np.zeros(B, dtype=bool)
            zh_bg_snr_np = np.full(B, 12.0, dtype=np.float32)
            rs_np = np.zeros((B, WINDOW_SAMPLES), dtype=np.float32)
            has_rs_np = np.zeros(B, dtype=bool)
            rs_snr_np = np.full(B, 14.0, dtype=np.float32)

            for bi, tid in enumerate(batch_ids):
                if tid >= 0:
                    w_raw, cls_idx, _, _ = targets[int(tid)]
                    w = sample_window_np(w_raw, rng, allow_speed=True)
                    w = splice_click(w, radio_clicks, rng)
                    wavs_np[bi] = w
                    labels_np[bi] = cls_idx
                    is_target_np[bi] = True

                    # 1. Chinese background voice mix (TTS + optional real squad/commentary):
                    #    When neg_snr_prob > 0: e.g. 40% +6..+18 dB, 40% 0..+6 dB, 20% -6..0 dB
                    use_zh = rng.random() < args.zh_mix_prob
                    if use_zh:
                        src_bank = zh_real_train_bank if (use_real_zh and rng.random() < args.real_zh_prob) else zh_train_bank
                        zh_bg_np[bi] = sample_noise_slice(src_bank, rng)
                        has_zh_bg_np[bi] = True
                        r_snr = rng.random()
                        if args.neg_snr_prob > 0.0:
                            if r_snr < args.neg_snr_prob:
                                zh_bg_snr_np[bi] = float(rng.uniform(-6.0, 0.0))
                            elif r_snr < args.neg_snr_prob + 0.40:
                                zh_bg_snr_np[bi] = float(rng.uniform(0.0, 6.0))
                            else:
                                zh_bg_snr_np[bi] = float(rng.uniform(6.0, 18.0))
                        elif r_snr < 0.80:
                            zh_bg_snr_np[bi] = float(rng.uniform(6.0, 18.0))
                        else:
                            zh_bg_snr_np[bi] = float(rng.uniform(0.0, 6.0))

                    # 2. Non-Chinese overlapping speech mixup (p=0.12)
                    if rng.random() < 0.12:
                        if rng.random() < 0.50 or num_classes <= 2:
                            ow = sample_noise_slice(hard_neg_bank, rng)
                        else:
                            oid = -1
                            for _ in range(8):
                                cand = int(rng.integers(0, target_count))
                                if targets[cand][1] != cls_idx:
                                    oid = cand
                                    break
                            ow = sample_window_np(targets[oid][0], rng, allow_speed=False) if oid >= 0 else sample_noise_slice(hard_neg_bank, rng)
                        ov_np[bi] = ow
                        has_ov_np[bi] = True
                        ov_rel_np[bi] = float(rng.uniform(6.0, 15.0))

                    # 3. Tarkov real background noise (lighter when simulating quiet extraction + Chinese chat)
                    if rng.random() < 0.72:
                        n1 = sample_noise_slice(noise_bank, rng)
                        if rng.random() < 0.15:
                            n2 = sample_noise_slice(noise_bank, rng)
                            n1 = n1 + n2 * float(rng.uniform(0.3, 0.9))
                        bg_noise_np[bi] = n1
                        has_bg_noise_np[bi] = True
                        snr_np[bi] = float(rng.uniform(4.0, 24.0)) if use_zh else float(rng.uniform(-2.0, 22.0))

                    if static_count > 0:
                        rs_np[bi] = sample_noise_slice(radio_static_bank, rng)
                        has_rs_np[bi] = True
                        rs_snr_np[bi] = float(rng.uniform(8.0, 20.0))
                else:
                    # Background / Reject class (0)
                    labels_np[bi] = 0
                    u = rng.random()
                    if u < 0.35:
                        # 35%: Chinese voice-chat hard negatives (mix real squad/commentary + TTS)
                        neg_bank = zh_real_train_bank if (use_real_zh and rng.random() < 0.50) else zh_train_bank
                        w = sample_noise_slice(neg_bank, rng)
                        if rng.random() < 0.15:
                            w2 = sample_noise_slice(neg_bank, rng)
                            w = w + w2 * float(rng.uniform(0.35, 0.85))
                        is_zh_neg_np[bi] = True
                        if rng.random() < 0.55:
                            bg_noise_np[bi] = sample_noise_slice(noise_bank, rng)
                            has_bg_noise_np[bi] = True
                            snr_np[bi] = float(rng.uniform(2.0, 22.0))
                    elif u < 0.63:
                        # 28%: Non-Chinese Tarkov hard negatives (Boss/Scav/Zombie, BTR, UN breath/agony, VSRF)
                        w = sample_noise_slice(hard_neg_bank, rng)
                        if rng.random() < 0.60:
                            bg_noise_np[bi] = sample_noise_slice(noise_bank, rng)
                            has_bg_noise_np[bi] = True
                            snr_np[bi] = float(rng.uniform(-2.0, 18.0))
                        if static_count > 0:
                            rs_np[bi] = sample_noise_slice(radio_static_bank, rng)
                            has_rs_np[bi] = True
                            rs_snr_np[bi] = float(rng.uniform(8.0, 20.0))
                    elif u < 0.85:
                        # 22%: Pure Tarkov noise
                        w = sample_noise_slice(noise_bank, rng)
                        if rng.random() < 0.35:
                            w = w + sample_noise_slice(noise_bank, rng) * float(rng.uniform(0.3, 1.0))
                    elif u < 0.93:
                        # 8%: Silence / near-silence / pink noise / dual hard neg
                        v = rng.random()
                        if v < 0.25:
                            w = rng.normal(0.0, 1e-4, size=WINDOW_SAMPLES).astype(np.float32)
                        elif v < 0.60:
                            w = make_pink_noise(WINDOW_SAMPLES, rng)
                        else:
                            w1 = sample_noise_slice(hard_neg_bank, rng)
                            w2 = sample_noise_slice(hard_neg_bank, rng)
                            w = (w1 + w2) * 0.5
                    else:
                        # 7%: Drowned-out target clips (6 dB guard band below -6 dB pos SNR when neg_snr_prob > 0)
                        tid2 = int(rng.integers(0, target_count))
                        w = sample_window_np(targets[tid2][0], rng, allow_speed=True)
                        bg_noise_np[bi] = sample_noise_slice(noise_bank, rng)
                        has_bg_noise_np[bi] = True
                        if args.neg_snr_prob > 0.0:
                            snr_np[bi] = float(rng.uniform(-16.0, -12.0))
                        else:
                            snr_np[bi] = float(rng.uniform(-12.0, -8.0))
                    wavs_np[bi] = w

            wavs_t = torch.from_numpy(wavs_np).to(device, non_blocking=True)
            y_t = torch.from_numpy(labels_np).to(device, non_blocking=True)
            is_t = torch.from_numpy(is_target_np).to(device, non_blocking=True)
            iz_t = torch.from_numpy(is_zh_neg_np).to(device, non_blocking=True)
            bg_t = torch.from_numpy(bg_noise_np).to(device, non_blocking=True)
            hbg_t = torch.from_numpy(has_bg_noise_np).to(device, non_blocking=True)
            snr_t = torch.from_numpy(snr_np).to(device, non_blocking=True)
            ov_t = torch.from_numpy(ov_np).to(device, non_blocking=True)
            hov_t = torch.from_numpy(has_ov_np).to(device, non_blocking=True)
            ovr_t = torch.from_numpy(ov_rel_np).to(device, non_blocking=True)
            zbg_t = torch.from_numpy(zh_bg_np).to(device, non_blocking=True)
            hzbg_t = torch.from_numpy(has_zh_bg_np).to(device, non_blocking=True)
            zbgs_t = torch.from_numpy(zh_bg_snr_np).to(device, non_blocking=True)
            rs_t = torch.from_numpy(rs_np).to(device, non_blocking=True)
            hrs_t = torch.from_numpy(has_rs_np).to(device, non_blocking=True)
            rss_t = torch.from_numpy(rs_snr_np).to(device, non_blocking=True)

            with torch.no_grad():
                aug_wav = augmentor.forward_wave(
                    wavs_t, is_t, bg_t, hbg_t, snr_t, ov_t, hov_t, ovr_t, rs_t, hrs_t, rss_t,
                    is_zh_neg=iz_t, zh_bg_wavs=zbg_t, has_zh_bg=hzbg_t, zh_bg_snrs=zbgs_t,
                )
                mel = frontend(aug_wav, cmvn=True)
                mel = augmentor.spec_augment(mel, p=0.80)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(mel)
                loss = criterion(logits, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.detach()) * B
            ep_ok += int((logits.detach().argmax(dim=-1) == y_t).sum().item())
            ep_n += B

        train_loss = ep_loss / max(1, ep_n)
        train_acc = ep_ok / max(1, ep_n)
        elapsed = time.perf_counter() - t0

        eval_stride = 2 if args.epochs <= 25 else 5
        if epoch == 1 or epoch % eval_stride == 0 or epoch == args.epochs:
            val_metrics = evaluate_val(model, val_x, val_y, val_kinds, device)
            entry = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "elapsed_sec": round(elapsed, 1),
                **val_metrics,
            }
            history.append(entry)
            extra_msg = ""
            if "split_clean_acc" in val_metrics:
                extra_msg += f" sp_c={val_metrics['split_clean_acc']*100:5.1f}% sp_a={val_metrics['split_aug_acc']*100:5.1f}%"
            if "un_zr_acc" in val_metrics:
                extra_msg += f" un_zr={val_metrics['un_zr_acc']*100:5.1f}% zr_rej={val_metrics['zr_recall']*100:5.1f}% zr_f85={val_metrics['zr_fpr_085']*100:4.1f}%"
            print(
                f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.3f} tr={train_acc*100:5.1f}% | "
                f"clean={val_metrics['clean_acc']*100:5.1f}% rad={val_metrics['radio_acc']*100:5.1f}% "
                f"n5={val_metrics['noise5dB_acc']*100:5.1f}% un_zh={val_metrics['un_zh_high_acc']*100:5.1f}% "
                f"rej={val_metrics['rej_recall']*100:5.1f}% zh_rej={val_metrics['zh_recall']*100:5.1f}% "
                f"zh_fpr85={val_metrics['zh_fpr_085']*100:4.1f}%{extra_msg} | {elapsed:.1f}s",
                flush=True,
            )
            split_ok = (val_metrics.get("split_clean_acc", 1.0) >= 1.0) if split_class_idxs else True
            should_save = False
            if split_ok and (not best_split_ok or val_metrics["score"] >= best_score):
                should_save = True
            elif not best_split_ok and not staged_ckpt.exists():
                should_save = True
            elif not best_split_ok and val_metrics["score"] >= best_score:
                should_save = True
            if should_save:
                if split_ok:
                    best_split_ok = True
                    best_score = val_metrics["score"]
                elif not best_split_ok:
                    best_score = val_metrics["score"]
                torch.save(
                    {"arch": args.arch, "num_classes": num_classes, "state_dict": model.state_dict(), "val": val_metrics, "epoch": epoch},
                    str(staged_ckpt),
                )
        elif epoch % 10 == 0:
            print(f"Epoch {epoch:02d}/{args.epochs} | loss={train_loss:.3f} tr={train_acc*100:5.1f}% | {elapsed:.1f}s", flush=True)

    ckpt = torch.load(str(staged_ckpt), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    onnx_name = "eft_voice_cls.onnx" if args.arch == "tc_resnet14" else f"eft_voice_cls_{args.arch}.onnx"
    staged_onnx = staging_dir / onnx_name
    staged_labels = staging_dir / labels_path.name
    max_diff = export_and_verify_onnx(model, staged_onnx)
    staged_labels.write_text(json.dumps(labels_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Atomically swap verified bundle (checkpoint + ONNX + labels) into models/
    onnx_path = MODELS_DIR / onnx_name
    os.replace(staged_ckpt, best_ckpt)
    os.replace(staged_onnx, onnx_path)
    os.replace(staged_labels, labels_path)
    shutil.rmtree(staging_dir, ignore_errors=True)

    elapsed_total = time.perf_counter() - t0
    sanitized = build_sanitized_history_payload(
        arch=args.arch,
        version=f"{args.history_tag}_zh_chat_anti_confusion",
        label_mode=args.label_mode,
        num_classes=num_classes,
        warm_info=warm_info,
        split_parents=split_parents,
        zh_mix_prob=args.zh_mix_prob,
        real_zh_prob=args.real_zh_prob,
        neg_snr_prob=args.neg_snr_prob,
        zh_tts_train_cnt=len(zh_train_bank),
        zh_tts_val_cnt=len(zh_val_bank),
        zh_real_train_cnt=len(zh_real_train_bank),
        zh_real_val_cnt=len(zh_real_val_bank),
        best_epoch=ckpt["epoch"],
        best_val=ckpt["val"],
        onnx_max_abs_diff=max_diff,
        total_elapsed_sec=elapsed_total,
        history=history,
    )

    hist_path = REPORTS_DIR / f"train_history_{args.arch}_{args.history_tag}.json"
    local_payload = {**sanitized, "onnx_path": str(onnx_path)}
    hist_path.write_text(json.dumps(local_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Permanently archive each round in its own timestamped folder (never overwrites prior runs!)
    from datetime import datetime, timezone
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = EXPERIMENTS_DIR / f"{stamp}_{args.arch}_{args.history_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "train_history.json").write_text(json.dumps(sanitized, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    run_cfg = {
        "arch": args.arch,
        "label_mode": args.label_mode,
        "epochs": args.epochs,
        "views_per_clip": args.views_per_clip,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "zh_mix_prob": args.zh_mix_prob,
        "real_zh_prob": args.real_zh_prob,
        "neg_snr_prob": args.neg_snr_prob,
        "warm_started": bool(use_warm_start),
        "split_group_count": len(split_parents),
        "history_tag": args.history_tag,
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Training {args.history_tag} complete! Best epoch={ckpt['epoch']} val={ckpt['val']} | archived -> {run_dir.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
