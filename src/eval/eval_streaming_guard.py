from __future__ import annotations
import os

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, WINDOW_SAMPLES, load_audio_16k_mono, mix_snr  # noqa: E402
from runtime.inference_engine import OnnxVoiceEngine  # noqa: E402
from runtime.overlay_app import build_guard, load_config  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DB_PATH = ROOT / "data" / "eft_subs.sqlite"
ZH_VAL_ROOT = ROOT / "data" / "val_zh_chat"
NOISE_ROOT = ROOT / "data" / "noise_pool"
OUT_JSON = ROOT / "reports" / "streaming_guard_eval.json"

_LP = butter(4, 2400.0, btype="lowpass", fs=SAMPLE_RATE, output="sos")
_VOIP = butter(3, [200.0, 5600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")


def voip_fx(w: np.ndarray, drive: float = 2.0) -> np.ndarray:
    orig = float(np.sqrt(np.mean(np.square(w))))
    b = sosfiltfilt(_VOIP, w.astype(np.float64)).astype(np.float32)
    c = np.tanh(b * drive) / drive
    nw = float(np.sqrt(np.mean(np.square(c))))
    return (c * (orig / nw)).astype(np.float32) if (orig > 1e-6 and nw > 1e-6) else c


def main() -> int:
    rng = np.random.default_rng(20261230)
    total_sec = 300.0
    total_len = int(total_sec * SAMPLE_RATE)
    stream = rng.normal(0.0, 1.5e-4, size=total_len).astype(np.float32)

    # 1. Fill entire 5-minute stream with continuous unseen low-vol Chinese Discord chat (-15 to -3 dB) + quiet ambient
    zh_paths = sorted(ZH_VAL_ROOT.rglob("*.wav"))
    noise_paths = sorted(NOISE_ROOT.rglob("*.wav"))[:80]
    zh_wavs = [voip_fx(load_audio_16k_mono(p), float(rng.uniform(1.6, 2.8))) for p in zh_paths]
    noise_wavs = [load_audio_16k_mono(p) for p in noise_paths]

    pos = int(0.3 * SAMPLE_RATE)
    while pos < total_len - SAMPLE_RATE:
        zw = zh_wavs[int(rng.integers(0, len(zh_wavs)))]
        att = float(rng.uniform(-15.0, -3.0))
        seg = zw * (10.0 ** (att / 20.0))
        end = min(total_len, pos + len(seg))
        stream[pos:end] += seg[: end - pos]
        pos = end + int(rng.uniform(0.15, 1.2) * SAMPLE_RATE)

    # Light Tarkov ambient bed across stream (-26 dB)
    apos = 0
    while apos < total_len:
        nw = noise_wavs[int(rng.integers(0, len(noise_wavs)))] * (10.0 ** (-26.0 / 20.0))
        end = min(total_len, apos + len(nw))
        stream[apos:end] += nw[: end - apos]
        apos = end

    # 2. Inject 20 timestamped quiet/distant priority=high UN extraction commands (balanced across action_type)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    picks: list[dict[str, Any]] = []
    for act in ("prohibition", "command", "warning", "status"):
        rows = conn.execute(
            "SELECT audio_id, clip_name, phrase_group_id, action_type, duration_sec, zh_text, file_path "
            "FROM audio_entries WHERE role='target' AND category='un_voice' AND priority='high' "
            "AND action_type=? AND needs_manual_review=0 AND duration_sec BETWEEN 1.6 AND 3.5 "
            "GROUP BY phrase_group_id ORDER BY audio_id LIMIT 5",
            (act,),
        ).fetchall()
        picks.extend(dict(r) for r in rows)
    conn.close()
    assert len(picks) == 20, f"Expected 20 picks, got {len(picks)}"

    events: list[dict[str, Any]] = []
    for i, p_meta in enumerate(picks):
        onset = 10.0 + i * 14.2  # well-spaced (> cooldown 5s) across 300s stream
        tw = load_audio_16k_mono(ROOT / p_meta["file_path"])
        tw = sosfiltfilt(_LP, tw.astype(np.float64)).astype(np.float32)
        gain_db = float(rng.uniform(-14.0, -10.0))
        tw = tw * (10.0 ** (gain_db / 20.0))
        # Ensure SNR relative to local Chinese chat bed is realistic (+6 to +15 dB)
        s0 = int(onset * SAMPLE_RATE)
        e0 = min(total_len, s0 + len(tw))
        local_bg = stream[s0:e0].copy()
        snr_db = float(rng.uniform(6.0, 15.0))
        mixed = mix_snr(tw[: e0 - s0], local_bg, snr_db, rng)
        stream[s0:e0] = mixed
        events.append(
            {
                "idx": i,
                "onset_sec": round(onset, 2),
                "end_sec": round(e0 / SAMPLE_RATE, 2),
                "phrase_group_id": p_meta["phrase_group_id"],
                "clip_name": p_meta["clip_name"],
                "action_type": p_meta["action_type"],
                "gain_db": round(gain_db, 1),
                "snr_db": round(snr_db, 1),
            }
        )

    stream = np.clip(stream, -0.99, 0.99)

    # 3. Run real production OnnxVoiceEngine + TriggerGuard with production config
    cfg = load_config()
    engine = OnnxVoiceEngine()
    guard = build_guard(cfg)
    hop = int(SAMPLE_RATE * float(cfg["hop_sec"]))
    positions = list(range(0, len(stream) - WINDOW_SAMPLES + 1, hop))

    t0 = time.perf_counter()
    triggers: list[dict[str, Any]] = []
    for pos_s in positions:
        win = stream[pos_s : pos_s + WINDOW_SAMPLES]
        t_sec = (pos_s + WINDOW_SAMPLES) / SAMPLE_RATE
        res = engine.predict_window(win)
        if guard.update(res, t_sec):
            triggers.append(
                {
                    "time_sec": round(t_sec, 2),
                    "label_key": res.label_key,
                    "prob": round(res.top1_prob, 4),
                    "bg_prob": round(res.bg_prob, 4),
                    "action_type": res.action_type,
                    "zh_text": res.zh_text,
                }
            )
    elapsed = time.perf_counter() - t0

    # Match triggers to annotated events
    matched_events = set()
    dup_triggers = 0
    wrong_label = 0
    false_triggers_outside = 0
    latencies: list[float] = []

    for tr in triggers:
        t = tr["time_sec"]
        match_ev = next((e for e in events if (e["onset_sec"] - 0.25) <= t <= (e["end_sec"] + 2.0)), None)
        if match_ev is None:
            false_triggers_outside += 1
        elif tr["label_key"] != match_ev["phrase_group_id"]:
            wrong_label += 1
        elif match_ev["idx"] in matched_events:
            dup_triggers += 1
        else:
            matched_events.add(match_ev["idx"])
            latencies.append(max(0.0, t - match_ev["onset_sec"]))

    hours = total_sec / 3600.0
    summary = {
        "stream_duration_sec": total_sec,
        "windows_evaluated": len(positions),
        "elapsed_sec": round(elapsed, 2),
        "mean_ms_per_window": round((elapsed * 1000.0) / max(1, len(positions)), 2),
        "config_used": {
            "energy_threshold": cfg["energy_threshold"],
            "adaptive_energy_gate": cfg["adaptive_energy_gate"],
            "conf_threshold": cfg["conf_threshold"],
            "min_hits": cfg["min_hits"],
            "short_clip_conf_threshold": cfg["short_clip_conf_threshold"],
            "short_clip_fast_path_conf": cfg.get("short_clip_fast_path_conf"),
            "cooldown_sec": cfg["cooldown_sec"],
        },
        "total_events": len(events),
        "exact_hits": len(matched_events),
        "event_recall": round(len(matched_events) / len(events), 4),
        "total_triggers": len(triggers),
        "false_triggers_outside": false_triggers_outside,
        "false_triggers_per_hour": round(false_triggers_outside / hours, 2),
        "wrong_label_triggers": wrong_label,
        "duplicate_triggers": dup_triggers,
        "latency_p50_sec": round(float(np.percentile(latencies, 50)), 2) if latencies else None,
        "latency_p95_sec": round(float(np.percentile(latencies, 95)), 2) if latencies else None,
        "missed_events": [e for e in events if e["idx"] not in matched_events],
        "triggers": triggers,
    }
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 5-MINUTE CONTINUOUS STREAMING TRIGGERGUARD EVAL ===")
    print(f"  Stream: {total_sec}s | Windows: {len(positions)} | Mean CPU latency: {summary['mean_ms_per_window']} ms/window")
    print(f"  Event Recall: {summary['exact_hits']}/{summary['total_events']} ({summary['event_recall']*100:.2f}%)")
    print(f"  False Triggers Outside: {false_triggers_outside} ({summary['false_triggers_per_hour']}/hour)")
    print(f"  Wrong-Label: {wrong_label} | Duplicates: {dup_triggers}")
    print(f"  Detection Latency: P50={summary['latency_p50_sec']}s | P95={summary['latency_p95_sec']}s")
    if summary["missed_events"]:
        print(f"  Missed: {summary['missed_events']}")
    print(f"  Saved: {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
