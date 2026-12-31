from __future__ import annotations
import os

import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyaudiowpatch as pyaudio

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import SAMPLE_RATE, WINDOW_SAMPLES, resample_to_16k  # noqa: E402


def list_wasapi_loopback_devices() -> list[dict[str, Any]]:
    p = pyaudio.PyAudio()
    devices: list[dict[str, Any]] = []
    try:
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            return devices
        wasapi_idx = int(wasapi_info["index"])
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if int(info.get("hostApi", -1)) == wasapi_idx and bool(info.get("isLoopbackDevice", False)):
                devices.append(
                    {
                        "index": int(info["index"]),
                        "name": str(info["name"]),
                        "channels": int(info["maxInputChannels"]),
                        "default_sample_rate": int(round(float(info["defaultSampleRate"]))),
                    }
                )
    finally:
        p.terminate()
    return devices


def validate_wasapi_loopback_device(dev: dict[str, Any], wasapi_idx: int) -> None:
    """Reject microphones, non-WASAPI devices, stale indices, or unsupported formats before opening."""
    host_api = int(dev.get("hostApi", -1))
    is_loopback = bool(dev.get("isLoopbackDevice", False))
    max_ch = int(dev.get("maxInputChannels", 0))
    sr = float(dev.get("defaultSampleRate", 0.0))
    name = str(dev.get("name", "<unknown>"))
    idx = dev.get("index", "?")
    if host_api != wasapi_idx:
        raise ValueError(f"Device [{idx}] '{name}' is not a WASAPI device (hostApi={host_api}, expected {wasapi_idx}).")
    if not is_loopback:
        raise ValueError(f"Device [{idx}] '{name}' is NOT a WASAPI loopback device (refusing to capture microphone input).")
    if max_ch < 1:
        raise ValueError(f"Device [{idx}] '{name}' has no input channels (maxInputChannels={max_ch}).")
    if sr < 8000.0:
        raise ValueError(f"Device [{idx}] '{name}' has invalid sample rate ({sr} Hz).")


class WasapiLoopbackCapture:
    """Non-intrusive Windows WASAPI Loopback audio capture into a 16 kHz mono ring buffer."""

    def __init__(self, device_index: int | None = None, window_samples: int = WINDOW_SAMPLES) -> None:
        self.device_index = device_index
        self.window_samples = window_samples
        self._ring = np.zeros(window_samples, dtype=np.float32)
        self._lock = threading.Lock()
        self._pa: pyaudio.PyAudio | None = None
        self._stream = None
        self._src_sr = 48000
        self._src_ch = 2
        self.active_device_name = ""

        # Freshness tracking to prevent stale buffer retriggers
        self._samples_written = 0
        self._generation = 0
        self._last_callback_ts = 0.0
        self._overflow_count = 0
        self._last_status = 0

    def _on_audio(self, in_data: bytes, frame_count: int, time_info: dict[str, Any], status: int):
        if status:
            with self._lock:
                self._last_status = int(status)
                if status & getattr(pyaudio, "paInputOverflow", 2):
                    self._overflow_count += 1

        raw = np.frombuffer(in_data, dtype=np.float32)
        if len(raw) == 0:
            return (None, pyaudio.paContinue)
        if self._src_ch > 1:
            usable = (len(raw) // self._src_ch) * self._src_ch
            if usable == 0:
                return (None, pyaudio.paContinue)
            mono = np.mean(raw[:usable].reshape(-1, self._src_ch), axis=1, dtype=np.float32)
        else:
            mono = raw
        if self._src_sr != SAMPLE_RATE:
            a16 = resample_to_16k(mono, self._src_sr)
        else:
            a16 = mono
        if len(a16) == 0:
            return (None, pyaudio.paContinue)

        now = time.monotonic()
        with self._lock:
            n = len(a16)
            if n >= self.window_samples:
                self._ring[:] = a16[-self.window_samples :]
            else:
                self._ring[:-n] = self._ring[n:]
                self._ring[-n:] = a16
            self._samples_written += n
            self._generation += 1
            self._last_callback_ts = now
        return (None, pyaudio.paContinue)

    def start(self) -> None:
        self._pa = pyaudio.PyAudio()
        try:
            wasapi_info = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_idx = int(wasapi_info["index"])
            if self.device_index is not None:
                dev = self._pa.get_device_info_by_index(int(self.device_index))
            else:
                dev = self._pa.get_default_wasapi_loopback()
            validate_wasapi_loopback_device(dev, wasapi_idx)

            self._src_ch = int(dev["maxInputChannels"])
            self._src_sr = int(round(float(dev["defaultSampleRate"])))
            self.active_device_name = str(dev["name"])

            with self._lock:
                self._ring[:] = 0.0
                self._samples_written = 0
                self._generation = 0
                self._last_callback_ts = 0.0
                self._overflow_count = 0
                self._last_status = 0

            frames_per_buf = max(256, int(round(self._src_sr * 0.05)))
            self._stream = self._pa.open(
                format=pyaudio.paFloat32,
                channels=self._src_ch,
                rate=self._src_sr,
                input=True,
                input_device_index=int(dev["index"]),
                frames_per_buffer=frames_per_buf,
                stream_callback=self._on_audio,
            )
            self._stream.start_stream()
        except Exception:
            self.stop()
            raise

    def read_snapshot(self) -> tuple[np.ndarray, int, float, int]:
        """Atomically return (window_copy, generation, last_callback_monotonic, samples_written)."""
        with self._lock:
            return (
                self._ring.copy(),
                self._generation,
                self._last_callback_ts,
                self._samples_written,
            )

    def read_window(self) -> np.ndarray:
        with self._lock:
            return self._ring.copy()

    def get_diagnostics(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "generation": self._generation,
                "samples_written": self._samples_written,
                "last_callback_ts": self._last_callback_ts,
                "overflow_count": self._overflow_count,
                "last_status": self._last_status,
            }

    def stop(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        pa = self._pa
        self._pa = None
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
