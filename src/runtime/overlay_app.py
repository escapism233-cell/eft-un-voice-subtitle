from __future__ import annotations
import os

import argparse
import ctypes
import json
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, WINDOW_SAMPLES, load_audio_16k_mono  # noqa: E402
from runtime.audio_capture import WasapiLoopbackCapture, list_wasapi_loopback_devices  # noqa: E402
from runtime.inference_engine import InferenceResult, OnnxVoiceEngine, TriggerGuard  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CONFIG_PATH = ROOT / "config" / "overlay_config.json"

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000

BADGE_MAP = {
    "un_voice": "[UNTAR]",
    "radio_dialogue": "[RADIO]",
    "radio_cue": "[CUE]",
}

ACTION_LABEL_MAP = {
    "prohibition": "高危禁止",
    "warning": "警告",
    "command": "指令",
    "status": "状态",
    "chatter": "背景",
}


def resolve_hud_style(priority: str, action_type: str) -> tuple[str, str, str]:
    """Return (accent_border_and_badge_fg, zh_fg, label_suffix)."""
    act_lbl = ACTION_LABEL_MAP.get(action_type, action_type)
    if priority == "high" and action_type == "prohibition":
        return ("#FF5252", "#FFEBEE", f"高危 · {act_lbl}")
    if priority == "high" and action_type == "warning":
        return ("#FF7043", "#FFF3E0", f"高危 · {act_lbl}")
    if priority == "high" and action_type == "command":
        return ("#FFD54F", "#FFFDE7", f"高危 · {act_lbl}")
    if priority == "high" and action_type == "status":
        return ("#69F0AE", "#E8F5E9", f"高危 · {act_lbl}")
    if priority == "medium":
        return ("#4FC3F7", "#FFFFFF", act_lbl)
    return ("#B0BEC5", "#ECEFF1", act_lbl)


def load_config() -> dict[str, Any]:
    default = {
        "x": 360,
        "y": 780,
        "width": 900,
        "hop_sec": 0.25,
        "energy_threshold": 0.0015,
        "adaptive_energy_gate": True,
        "adaptive_floor_margin": 1.35,
        "energy_threshold_max": 0.006,
        "stale_timeout_sec": 1.0,
        "conf_threshold": 0.85,
        "bg_max_prob": 0.25,
        "min_hits": 2,
        "short_clip_sec": 1.5,
        "short_clip_conf_threshold": 0.90,
        "short_clip_min_hits": 2,
        "short_clip_fast_path_conf": None,
        "cooldown_sec": 5.0,
        "display_sec": 4.5,
        "show_en": True,
        "device_index": None,
    }
    if CONFIG_PATH.is_file():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                default.update(saved)
        except Exception as exc:
            print(f"[WARN] Failed to parse {CONFIG_PATH} ({exc}); using defaults.", flush=True)
    if float(default["hop_sec"]) <= 0:
        raise ValueError(f"Invalid hop_sec={default['hop_sec']}; must be > 0.")
    return default


def save_config(cfg: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def apply_self_clickthrough(widget: tk.Tk) -> None:
    """Apply click-through WS_EX_TRANSPARENT ONLY to our own tkinter window hwnd."""
    widget.update_idletasks()
    hwnd = ctypes.windll.user32.GetParent(widget.winfo_id())
    if hwnd == 0:
        hwnd = widget.winfo_id()
    ex_style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    new_style = ex_style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE
    ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)


def build_guard(cfg: dict[str, Any]) -> TriggerGuard:
    sfp = cfg.get("short_clip_fast_path_conf")
    return TriggerGuard(
        energy_threshold=float(cfg["energy_threshold"]),
        adaptive_energy_gate=bool(cfg.get("adaptive_energy_gate", True)),
        adaptive_floor_margin=float(cfg.get("adaptive_floor_margin", 1.35)),
        energy_threshold_max=float(cfg.get("energy_threshold_max", 0.006)),
        conf_threshold=float(cfg["conf_threshold"]),
        bg_max_prob=float(cfg["bg_max_prob"]),
        min_hits=int(cfg["min_hits"]),
        short_clip_sec=float(cfg.get("short_clip_sec", 1.5)),
        short_clip_conf_threshold=float(cfg.get("short_clip_conf_threshold", 0.90)),
        short_clip_min_hits=int(cfg.get("short_clip_min_hits", 2)),
        short_clip_fast_path_conf=float(sfp) if sfp is not None else None,
        cooldown_sec=float(cfg["cooldown_sec"]),
    )


class SubtitleOverlay:
    def __init__(self, cfg: dict[str, Any], setup_mode: bool = False) -> None:
        self.cfg = cfg
        self.setup_mode = setup_mode
        self._closing = False
        self._ui_queue: queue.Queue[InferenceResult | None] = queue.Queue(maxsize=32)

        self.root = tk.Tk()
        self.root.title("EFT Voice Subtitle Overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        bg_key = "#010101"
        self.root.configure(bg=bg_key)
        self.root.attributes("-transparentcolor", bg_key)
        self.root.geometry(f"{int(cfg['width'])}x140+{int(cfg['x'])}+{int(cfg['y'])}")

        panel_bg = "#1B263B" if setup_mode else "#10141C"
        self.frame = tk.Frame(
            self.root,
            bg=panel_bg,
            padx=16,
            pady=10,
            highlightthickness=2 if setup_mode else 0,
            highlightbackground="#4FC3F7",
        )
        self.frame.pack(fill="both", expand=True)

        self.badge_lbl = tk.Label(self.frame, text="", font=("Segoe UI", 11, "bold"), fg="#4FC3F7", bg=panel_bg)
        self.badge_lbl.pack(anchor="w")

        self.zh_lbl = tk.Label(
            self.frame,
            text="拖动此窗定位，完成后按 Esc 保存并退出（锁定模式自动鼠标穿透）" if setup_mode else "",
            font=("Microsoft YaHei UI", 16, "bold"),
            fg="#FFFFFF",
            bg=panel_bg,
            wraplength=int(cfg["width"]) - 40,
            justify="left",
        )
        self.zh_lbl.pack(anchor="w", pady=(2, 0))

        self.en_lbl = tk.Label(
            self.frame,
            text="",
            font=("Segoe UI", 12),
            fg="#CFD8DC",
            bg=panel_bg,
            wraplength=int(cfg["width"]) - 40,
            justify="left",
        )
        self.en_lbl.pack(anchor="w", pady=(2, 0))

        self._clear_after_id: str | None = None
        self._poll_after_id: str | None = None
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        if setup_mode:
            self._drag_x = 0
            self._drag_y = 0
            for w in (self.frame, self.badge_lbl, self.zh_lbl, self.en_lbl):
                w.bind("<ButtonPress-1>", self._start_drag)
                w.bind("<B1-Motion>", self._do_drag)
            self.root.bind("<Escape>", self._save_and_quit)
        else:
            apply_self_clickthrough(self.root)
            self.frame.pack_forget()
            self._poll_after_id = self.root.after(40, self._poll_queue)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _do_drag(self, event: tk.Event) -> None:
        nx = event.x_root - self._drag_x
        ny = event.y_root - self._drag_y
        self.root.geometry(f"+{nx}+{ny}")

    def _save_and_quit(self, _event: tk.Event) -> None:
        self.cfg["x"] = self.root.winfo_x()
        self.cfg["y"] = self.root.winfo_y()
        save_config(self.cfg)
        print(f"Saved overlay position: ({self.cfg['x']}, {self.cfg['y']}) -> {CONFIG_PATH}", flush=True)
        self.close()

    def show_subtitle(self, res: InferenceResult) -> None:
        """Thread-safe enqueue; only Tk's main thread touches widgets."""
        if self._closing:
            return
        try:
            self._ui_queue.put_nowait(res)
        except queue.Full:
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._ui_queue.put_nowait(res)
            except queue.Full:
                pass

    def request_close(self) -> None:
        """Thread-safe close signal from worker thread."""
        if self._closing:
            return
        try:
            self._ui_queue.put_nowait(None)
        except queue.Full:
            try:
                self._ui_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._ui_queue.put_nowait(None)
            except queue.Full:
                pass

    def _render_result(self, res: InferenceResult) -> None:
        src_badge = BADGE_MAP.get(res.category, "[VOICE]")
        accent, zh_fg, act_suffix = resolve_hud_style(res.priority, res.action_type)
        review_tag = " [待核]" if res.needs_manual_review else ""
        self.badge_lbl.config(
            text=f"{src_badge} · {act_suffix}{review_tag}  {res.top1_prob*100:.0f}%",
            fg=accent,
        )
        self.frame.config(highlightthickness=2, highlightbackground=accent)
        zh = res.zh_text.strip() or res.en_text.strip() or res.label_key
        self.zh_lbl.config(text=zh, fg=zh_fg)
        if self.cfg.get("show_en", True) and res.en_text.strip() and res.zh_text.strip():
            self.en_lbl.config(text=res.en_text.strip())
        else:
            self.en_lbl.config(text="")
        if not self.frame.winfo_ismapped():
            self.frame.pack(fill="both", expand=True)
        if self._clear_after_id is not None:
            self.root.after_cancel(self._clear_after_id)
        ms = int(float(self.cfg.get("display_sec", 4.5)) * 1000)
        self._clear_after_id = self.root.after(ms, self._hide)

    def _poll_queue(self) -> None:
        if self._closing:
            return
        try:
            while True:
                item = self._ui_queue.get_nowait()
                if item is None:
                    self.close()
                    return
                self._render_result(item)
        except queue.Empty:
            pass
        self._poll_after_id = self.root.after(40, self._poll_queue)

    def _hide(self) -> None:
        if not self._closing and not self.setup_mode and self.frame.winfo_ismapped():
            self.frame.pack_forget()
        self._clear_after_id = None

    def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        for aid in (self._poll_after_id, self._clear_after_id):
            if aid is not None:
                try:
                    self.root.after_cancel(aid)
                except Exception:
                    pass
        self._poll_after_id = None
        self._clear_after_id = None
        try:
            self.root.destroy()
        except Exception:
            pass


def compute_replay_positions(audio_len: int, hop: int) -> list[int]:
    if audio_len <= WINDOW_SAMPLES:
        return [0]
    positions = list(range(0, audio_len - WINDOW_SAMPLES + 1, hop))
    tail = audio_len - WINDOW_SAMPLES
    if positions[-1] != tail:
        positions.append(tail)
    return positions


def run_replay(wav_path: Path, cfg: dict[str, Any], headless: bool) -> int:
    engine = OnnxVoiceEngine()
    guard = build_guard(cfg)
    audio = load_audio_16k_mono(wav_path)
    hop = max(160, int(SAMPLE_RATE * float(cfg["hop_sec"])))
    orig_len = len(audio)
    if orig_len < WINDOW_SAMPLES:
        # Pad with trailing silence so at least 2 hops can be evaluated consistently with debounce
        pad_len = WINDOW_SAMPLES + hop
        padded = np.zeros(pad_len, dtype=np.float32)
        padded[:orig_len] = audio
        audio = padded

    positions = compute_replay_positions(len(audio), hop)
    events: list[dict[str, Any]] = []
    infer_times: list[float] = []

    for pos in positions:
        win = audio[pos : pos + WINDOW_SAMPLES]
        t_sec = (pos + min(WINDOW_SAMPLES, len(win))) / SAMPLE_RATE
        res = engine.predict_window(win)
        infer_times.append(res.infer_ms)
        if guard.update(res, t_sec):
            evt = {
                "time_sec": round(t_sec, 2),
                "label_key": res.label_key,
                "category": res.category,
                "priority": res.priority,
                "action_type": res.action_type,
                "needs_manual_review": res.needs_manual_review,
                "prob": round(res.top1_prob, 4),
                "bg_prob": round(res.bg_prob, 4),
                "en_text": res.en_text,
                "zh_text": res.zh_text,
                "infer_ms": round(res.infer_ms, 2),
            }
            events.append(evt)
            print(json.dumps(evt, ensure_ascii=False), flush=True)

    summary = {
        "wav": str(wav_path),
        "duration_sec": round(orig_len / SAMPLE_RATE, 2),
        "windows_evaluated": len(positions),
        "mean_infer_ms": round(sum(infer_times) / max(1, len(infer_times)), 2),
        "trigger_count": len(events),
        "triggers": events,
    }
    if headless:
        print("REPLAY_SUMMARY=" + json.dumps(summary, ensure_ascii=False), flush=True)
        return 0

    overlay = SubtitleOverlay(cfg, setup_mode=False)
    stop_evt = threading.Event()

    def _play_events() -> None:
        t_start = time.monotonic()
        for evt in events:
            wait = max(0.0, evt["time_sec"] - (time.monotonic() - t_start))
            if stop_evt.wait(wait):
                return
            overlay.show_subtitle(
                InferenceResult(
                    class_idx=1,
                    label_key=evt["label_key"],
                    category=evt["category"],
                    en_text=evt["en_text"],
                    zh_text=evt["zh_text"],
                    bg_prob=evt["bg_prob"],
                    top1_prob=evt["prob"],
                    top2_prob=0.0,
                    rms=0.1,
                    infer_ms=evt["infer_ms"],
                    action_type=evt.get("action_type", "chatter"),
                    priority=evt.get("priority", "low"),
                    needs_manual_review=bool(evt.get("needs_manual_review", False)),
                )
            )
        if not stop_evt.wait(float(cfg.get("display_sec", 4.5)) + 0.5):
            overlay.request_close()

    worker = threading.Thread(target=_play_events, daemon=True)
    worker.start()
    try:
        overlay.root.mainloop()
    finally:
        stop_evt.set()
        worker.join(timeout=2.0)
        overlay.close()
    return 0


def run_live(cfg: dict[str, Any], setup_mode: bool, device_index: int | None) -> int:
    overlay = SubtitleOverlay(cfg, setup_mode=setup_mode)
    if setup_mode:
        overlay.root.mainloop()
        return 0

    engine = OnnxVoiceEngine()
    guard = build_guard(cfg)
    cap = WasapiLoopbackCapture(device_index=device_index)
    stop_evt = threading.Event()
    worker: threading.Thread | None = None

    try:
        cap.start()
        print(f"Live WASAPI Loopback active on: {cap.active_device_name}", flush=True)
        print("Overlay locked (click-through). Close this terminal (Ctrl+C) to exit.", flush=True)

        def _loop() -> None:
            hop = float(cfg["hop_sec"])
            stale_timeout = float(cfg.get("stale_timeout_sec", 1.0))
            last_gen = -1
            stale_warned = False

            while not stop_evt.is_set():
                t0 = time.monotonic()
                try:
                    win, gen, last_cb_ts, samples_written = cap.read_snapshot()
                    is_stale = (
                        samples_written == 0
                        or gen == last_gen
                        or (last_cb_ts > 0.0 and (t0 - last_cb_ts) > stale_timeout)
                    )
                    if is_stale:
                        guard.reset_state(reset_floor=False)
                        if samples_written > 0 and not stale_warned and last_cb_ts > 0.0 and (t0 - last_cb_ts) > stale_timeout:
                            print("[WARN] WASAPI loopback callback stalled; pausing inference until audio resumes.", flush=True)
                            stale_warned = True
                    else:
                        stale_warned = False
                        last_gen = gen
                        res = engine.predict_window(win)
                        if guard.update(res, t0):
                            print(
                                f"[{res.category}|{res.priority}/{res.action_type}] ({res.top1_prob*100:.1f}%, {res.infer_ms:.1f}ms) "
                                f"{res.zh_text or res.en_text}",
                                flush=True,
                            )
                            overlay.show_subtitle(res)
                except Exception as exc:
                    print(f"[ERR] Inference loop error: {exc}", flush=True)
                    guard.reset_state(reset_floor=False)
                elapsed = time.monotonic() - t0
                stop_evt.wait(max(0.01, hop - elapsed))

        worker = threading.Thread(target=_loop, daemon=True)
        worker.start()
        overlay.root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        if worker is not None:
            worker.join(timeout=2.0)
        cap.stop()
        overlay.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="live", choices=["live", "replay", "list-devices"])
    parser.add_argument("--wav", type=Path, help="Offline WAV path for replay mode")
    parser.add_argument("--headless", action="store_true", help="Print JSON triggers without GUI in replay mode")
    parser.add_argument("--setup", action="store_true", help="Unlock overlay for drag-to-position")
    parser.add_argument("--device-index", type=int, default=None, help="WASAPI loopback device index")
    parser.add_argument("--energy-threshold", type=float, default=None, help="Override conservative RMS energy gate")
    parser.add_argument("--no-adaptive-gate", action="store_true", help="Disable adaptive ambient-floor energy gate")
    parser.add_argument("--conf-threshold", type=float, default=None, help="Override base confidence threshold")
    parser.add_argument("--min-hits", type=int, default=None, help="Override consecutive hit debounce count")
    args = parser.parse_args()

    if args.mode == "list-devices":
        devs = list_wasapi_loopback_devices()
        print(json.dumps(devs, ensure_ascii=False, indent=2))
        return 0

    cfg = load_config()
    if args.energy_threshold is not None:
        cfg["energy_threshold"] = args.energy_threshold
    if args.no_adaptive_gate:
        cfg["adaptive_energy_gate"] = False
    if args.conf_threshold is not None:
        cfg["conf_threshold"] = args.conf_threshold
    if args.min_hits is not None:
        cfg["min_hits"] = args.min_hits
    if args.mode == "replay":
        if args.wav is None:
            raise ValueError("--wav is required for --mode replay")
        return run_replay(args.wav, cfg, args.headless)

    dev_idx = args.device_index if args.device_index is not None else cfg.get("device_index")
    return run_live(cfg, args.setup, dev_idx)


if __name__ == "__main__":
    raise SystemExit(main())
