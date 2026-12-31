from __future__ import annotations
import os

import hashlib
import json
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import WINDOW_SAMPLES, compute_log_mel, pad_or_crop_window  # noqa: E402

MODELS_DIR = ROOT / "models"
DB_PATH = ROOT / "data" / "eft_subs.sqlite"


def compute_labels_sha256(labels: list[dict[str, Any]]) -> str:
    """Deterministic digest of ordered (class_idx, label_key) pairs to guard ONNX/label pairing."""
    payload = json.dumps(
        [[int(x["class_idx"]), str(x["label_key"])] for x in labels],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_labels_manifest(meta: dict[str, Any], onnx_num_classes: int | None = None) -> list[dict[str, Any]]:
    labels = meta.get("labels")
    if not isinstance(labels, list) or len(labels) < 2:
        raise ValueError("Invalid labels.json: 'labels' must be a list with at least 2 classes.")
    for i, item in enumerate(labels):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid labels.json entry at index {i}: expected dict.")
        if int(item.get("class_idx", -1)) != i:
            raise ValueError(f"Non-contiguous or reordered class_idx at position {i}: got {item.get('class_idx')}.")
        if not str(item.get("label_key", "")).strip():
            raise ValueError(f"Empty label_key at class_idx={i}.")
    if labels[0]["label_key"] != "__BACKGROUND__":
        raise ValueError(f"class_idx=0 must be '__BACKGROUND__', got {labels[0]['label_key']!r}.")
    expected_sha = meta.get("labels_sha256")
    if expected_sha:
        actual_sha = compute_labels_sha256(labels)
        if actual_sha != expected_sha:
            raise ValueError(
                f"labels.json integrity mismatch: expected labels_sha256={expected_sha}, got {actual_sha}."
            )
    if onnx_num_classes is not None and int(onnx_num_classes) != len(labels):
        raise ValueError(
            f"ONNX output class count ({onnx_num_classes}) does not match labels.json ({len(labels)})."
        )
    return labels


def compute_active_rms(audio_16k: np.ndarray, frame_len: int = 1600) -> float:
    """RMS of the loudest 25% of 100 ms frames so short quiet calls aren't diluted by silence padding."""
    sig = np.asarray(audio_16k, dtype=np.float32)
    n = len(sig)
    if n < frame_len:
        return float(np.sqrt(np.mean(np.square(sig)))) if n > 0 else 0.0
    n_frames = n // frame_len
    frames = sig[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    k = max(1, int(np.ceil(n_frames * 0.25)))
    top_rms = np.partition(frame_rms, -k)[-k:]
    return float(np.sqrt(np.mean(np.square(top_rms))))


@dataclass
class InferenceResult:
    class_idx: int
    label_key: str
    category: str
    en_text: str
    zh_text: str
    bg_prob: float
    top1_prob: float
    top2_prob: float
    rms: float
    infer_ms: float
    action_type: str = "chatter"
    priority: str = "low"
    needs_manual_review: bool = False
    active_rms: float = 0.0
    clip_duration_sec: float = 2.0


class OnnxVoiceEngine:
    """Pure-CPU ONNX Runtime classifier (zero PyTorch dependency, zero GPU usage)."""

    def __init__(
        self,
        onnx_path: Path = MODELS_DIR / "eft_voice_cls.onnx",
        labels_path: Path = MODELS_DIR / "labels.json",
        db_path: Path = DB_PATH,
        threads: int = 2,
    ) -> None:
        meta = json.loads(labels_path.read_text(encoding="utf-8"))
        # Validate label structure and hash BEFORE opening DB overrides
        self.labels: list[dict[str, Any]] = validate_labels_manifest(meta, onnx_num_classes=None)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        out_shape = self.session.get_outputs()[0].shape
        out_classes = out_shape[-1] if out_shape and isinstance(out_shape[-1], int) else None
        validate_labels_manifest(meta, onnx_num_classes=out_classes)

        if db_path.is_file():
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            db_cols = {r[1] for r in conn.execute("PRAGMA table_info(audio_entries)")}
            has_cal = {"action_type", "priority", "needs_manual_review"}.issubset(db_cols)
            sql = (
                "SELECT phrase_group_id, en_text, zh_text, duration_sec, "
                + ("action_type, priority, needs_manual_review " if has_cal else "'' AS action_type, '' AS priority, 0 AS needs_manual_review ")
                + "FROM audio_entries WHERE role='target' AND phrase_group_id != '' "
                + "ORDER BY phrase_group_id, audio_id"
            )
            pg_lookup: dict[str, dict[str, Any]] = {}
            for r in conn.execute(sql):
                pg = r["phrase_group_id"]
                dur = float(r["duration_sec"] or 2.0)
                cur = pg_lookup.get(pg)
                if cur is None:
                    pg_lookup[pg] = {
                        "en_text": r["en_text"] or "",
                        "zh_text": r["zh_text"] or "",
                        "action_type": r["action_type"] or "",
                        "priority": r["priority"] or "",
                        "needs_manual_review": bool(int(r["needs_manual_review"] or 0)),
                        "min_duration_sec": dur,
                        "max_duration_sec": dur,
                    }
                else:
                    if not cur["zh_text"] and r["zh_text"]:
                        cur["zh_text"] = r["zh_text"]
                        cur["en_text"] = r["en_text"] or cur["en_text"]
                    if not cur["action_type"] and r["action_type"]:
                        cur["action_type"] = r["action_type"]
                    if not cur["priority"] and r["priority"]:
                        cur["priority"] = r["priority"]
                    cur["needs_manual_review"] = cur["needs_manual_review"] or bool(int(r["needs_manual_review"] or 0))
                    cur["min_duration_sec"] = min(cur["min_duration_sec"], dur)
                    cur["max_duration_sec"] = max(cur["max_duration_sec"], dur)
            conn.close()
            for item in self.labels:
                key = item["label_key"]
                if key in pg_lookup:
                    info = pg_lookup[key]
                    if info["en_text"]:
                        item["en_text"] = info["en_text"]
                    if info["zh_text"]:
                        item["zh_text"] = info["zh_text"]
                    item["duration_sec"] = round(info["min_duration_sec"], 4)
                    item["max_duration_sec"] = round(info["max_duration_sec"], 4)
                    if has_cal:
                        if info["action_type"]:
                            item["action_type"] = info["action_type"]
                        if info["priority"]:
                            item["priority"] = info["priority"]
                        item["needs_manual_review"] = info["needs_manual_review"]

    def predict_window(self, audio_16k: np.ndarray) -> InferenceResult:
        t0 = time.perf_counter()
        w = pad_or_crop_window(audio_16k, WINDOW_SAMPLES, center=True)
        rms = float(np.sqrt(np.mean(np.square(w))))
        active_rms = compute_active_rms(w)
        mel = compute_log_mel(w, cmvn=True)[None, None, :, :].astype(np.float32)
        logits = self.session.run(None, {self.input_name: mel})[0][0]
        m = float(np.max(logits))
        exp_l = np.exp(logits - m)
        probs = exp_l / float(np.sum(exp_l))

        bg_prob = float(probs[0])
        top2 = np.argpartition(probs, -2)[-2:]
        top2 = top2[np.argsort(probs[top2])[::-1]]
        idx1, idx2 = int(top2[0]), int(top2[1])
        p1, p2 = float(probs[idx1]), float(probs[idx2])
        meta = self.labels[idx1]
        infer_ms = (time.perf_counter() - t0) * 1000.0
        eff_dur = float(meta.get("max_duration_sec", meta.get("duration_sec", 2.0)) or 2.0)
        return InferenceResult(
            class_idx=idx1,
            label_key=meta["label_key"],
            category=meta["category"],
            en_text=meta.get("en_text", ""),
            zh_text=meta.get("zh_text", ""),
            bg_prob=bg_prob,
            top1_prob=p1,
            top2_prob=p2,
            rms=rms,
            infer_ms=infer_ms,
            action_type=meta.get("action_type", "chatter") or "chatter",
            priority=meta.get("priority", "low") or "low",
            needs_manual_review=bool(meta.get("needs_manual_review", False)),
            active_rms=active_rms,
            clip_duration_sec=eff_dur,
        )


class TriggerGuard:
    """Conservative adaptive energy gate (frozen during target speech) + debounce + short-clip guard."""

    def __init__(
        self,
        energy_threshold: float = 0.0015,
        adaptive_energy_gate: bool = True,
        adaptive_floor_margin: float = 1.35,
        energy_threshold_max: float = 0.006,
        conf_threshold: float = 0.85,
        bg_max_prob: float = 0.25,
        min_hits: int = 2,
        fast_path_conf: float = 0.96,
        short_clip_sec: float = 1.5,
        short_clip_conf_threshold: float = 0.90,
        short_clip_min_hits: int = 2,
        short_clip_fast_path_conf: float | None = None,
        cooldown_sec: float = 5.0,
    ) -> None:
        self.energy_threshold = float(energy_threshold)
        self.adaptive_energy_gate = bool(adaptive_energy_gate)
        self.adaptive_floor_margin = float(adaptive_floor_margin)
        self.energy_threshold_max = float(energy_threshold_max)
        self.conf_threshold = float(conf_threshold)
        self.bg_max_prob = float(bg_max_prob)
        self.min_hits = int(min_hits)
        self.fast_path_conf = float(fast_path_conf)
        self.short_clip_sec = float(short_clip_sec)
        self.short_clip_conf_threshold = float(short_clip_conf_threshold)
        self.short_clip_min_hits = int(short_clip_min_hits)
        self.short_clip_fast_path_conf = (
            float(short_clip_fast_path_conf) if short_clip_fast_path_conf is not None else None
        )
        self.cooldown_sec = float(cooldown_sec)

        self._rms_history: deque[float] = deque(maxlen=40)
        self._last_key: str | None = None
        self._streak: int = 0
        self._last_trigger_ts: dict[str, float] = {}

    def reset_state(self, reset_floor: bool = False) -> None:
        self._last_key = None
        self._streak = 0
        if reset_floor:
            self._rms_history.clear()

    def effective_energy_threshold(self) -> float:
        if not self.adaptive_energy_gate or len(self._rms_history) < 8:
            return self.energy_threshold
        floor_rms = float(np.percentile(np.fromiter(self._rms_history, dtype=np.float32), 10))
        dyn = floor_rms * self.adaptive_floor_margin
        return max(self.energy_threshold, min(self.energy_threshold_max, dyn))

    def update(self, res: InferenceResult, now_sec: float) -> bool:
        sig_energy = max(res.rms, res.active_rms)
        gate = self.effective_energy_threshold()

        # Update adaptive ambient floor ONLY on background/low-confidence windows so sustained speech doesn't inflate it
        if res.class_idx == 0 or res.top1_prob < 0.50:
            self._rms_history.append(res.rms)

        if sig_energy < gate:
            self._last_key = None
            self._streak = 0
            return False

        is_short = res.clip_duration_sec < self.short_clip_sec
        req_conf = max(self.conf_threshold, self.short_clip_conf_threshold) if is_short else self.conf_threshold
        req_hits = max(self.min_hits, self.short_clip_min_hits) if is_short else self.min_hits

        if res.class_idx == 0 or res.bg_prob >= self.bg_max_prob or res.top1_prob < req_conf:
            self._last_key = None
            self._streak = 0
            return False

        if res.label_key == self._last_key:
            self._streak += 1
        else:
            self._last_key = res.label_key
            self._streak = 1

        if is_short:
            fast_ok = (
                self.short_clip_fast_path_conf is not None
                and res.top1_prob >= self.short_clip_fast_path_conf
                and res.bg_prob < 0.05
            )
        else:
            fast_ok = res.top1_prob >= self.fast_path_conf and res.bg_prob < 0.05

        if self._streak < req_hits and not fast_ok:
            return False

        prev_ts = self._last_trigger_ts.get(res.label_key, -1e9)
        if (now_sec - prev_ts) < self.cooldown_sec:
            return False

        self._last_trigger_ts[res.label_key] = now_sec
        # Rearm streak after triggering so re-triggering after cooldown requires fresh consecutive hits
        self._last_key = None
        self._streak = 0
        return True
