from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

SAMPLE_RATE = 16000
WINDOW_SEC = 2.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SEC)  # 32000
N_FFT = 512
HOP_LENGTH = 160  # 10 ms at 16 kHz
WIN_LENGTH = 400  # 25 ms at 16 kHz
N_MELS = 64
FMIN = 60.0
FMAX = 7600.0
# With center=True (reflect pad n_fft//2 = 256) on 32000 samples -> 201 frames
TARGET_FRAMES = 201


def _hz_to_mel(hz: float | np.ndarray) -> float | np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = FMIN,
    fmax: float = FMAX,
) -> np.ndarray:
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        if f_center > f_left:
            up = (fft_freqs - f_left) / (f_center - f_left)
        else:
            up = np.zeros_like(fft_freqs)
        if f_right > f_center:
            down = (f_right - fft_freqs) / (f_right - f_center)
        else:
            down = np.zeros_like(fft_freqs)
        weights = np.maximum(0.0, np.minimum(up, down))
        # Slaney-like area normalization
        enorm = 2.0 / max(1e-8, (f_right - f_left))
        fb[m] = (weights * enorm).astype(np.float32)
    return fb


_MEL_FB = _build_mel_filterbank()
_HANN_WIN = np.hanning(WIN_LENGTH).astype(np.float32)
_RADIO_SOS_16K = butter(4, [300.0, 3400.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if sr == SAMPLE_RATE:
        return audio.astype(np.float32, copy=False)
    g = math.gcd(int(sr), SAMPLE_RATE)
    up = SAMPLE_RATE // g
    down = int(sr) // g
    out = resample_poly(audio, up, down).astype(np.float32)
    return out


def load_audio_16k_mono(path: str | Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = np.mean(data, axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        data = resample_to_16k(data, sr)
    return np.ascontiguousarray(data, dtype=np.float32)


def pad_or_crop_window(
    audio_16k: np.ndarray,
    target_len: int = WINDOW_SAMPLES,
    center: bool = True,
    offset: int | None = None,
) -> np.ndarray:
    n = len(audio_16k)
    if n == target_len:
        return audio_16k
    if n > target_len:
        if offset is not None:
            start = max(0, min(n - target_len, int(offset)))
        elif center:
            start = (n - target_len) // 2
        else:
            start = 0
        return np.ascontiguousarray(audio_16k[start : start + target_len], dtype=np.float32)
    out = np.zeros(target_len, dtype=np.float32)
    if center:
        pad_left = (target_len - n) // 2
        out[pad_left : pad_left + n] = audio_16k
    else:
        out[:n] = audio_16k
    return out


def compute_log_mel(audio_16k: np.ndarray, cmvn: bool = True) -> np.ndarray:
    """Compute (64, T) Log-Mel spectrogram using pure NumPy."""
    sig = np.asarray(audio_16k, dtype=np.float32)
    pad = N_FFT // 2
    if len(sig) <= pad:
        padded = np.pad(sig, (pad, pad), mode="constant")
    else:
        padded = np.pad(sig, (pad, pad), mode="reflect")

    n_frames = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    if n_frames <= 0:
        padded = np.pad(sig, (pad, N_FFT), mode="constant")
        n_frames = 1 + (len(padded) - N_FFT) // HOP_LENGTH

    # Strided framing (zero copy)
    strides = (padded.strides[0] * HOP_LENGTH, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, N_FFT),
        strides=strides,
        writeable=False,
    )
    # Center 400-sample Hann window inside 512-point FFT frame
    win_start = (N_FFT - WIN_LENGTH) // 2
    win_buf = np.zeros((n_frames, N_FFT), dtype=np.float32)
    win_buf[:, win_start : win_start + WIN_LENGTH] = frames[:, win_start : win_start + WIN_LENGTH] * _HANN_WIN

    spec = np.fft.rfft(win_buf, n=N_FFT, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # (T, 257)
    mel = _MEL_FB @ power.T  # (64, T)
    log_mel = np.log(np.maximum(mel, 1e-10)).astype(np.float32)
    if cmvn:
        mean = float(np.mean(log_mel))
        std = float(np.std(log_mel))
        if std > 1e-5:
            log_mel = (log_mel - mean) / std
        else:
            log_mel = log_mel - mean
    return log_mel


def window_to_pooled_descriptor(log_mel: np.ndarray, n_segments: int = 6) -> np.ndarray:
    """Split (64, T) into n_segments along time, average per segment, flatten & L2-normalize."""
    t = log_mel.shape[1]
    if t < n_segments:
        pad = np.repeat(log_mel[:, -1:], n_segments - t, axis=1)
        log_mel = np.concatenate([log_mel, pad], axis=1)
        t = log_mel.shape[1]
    parts = np.array_split(log_mel, n_segments, axis=1)
    vec = np.concatenate([np.mean(p, axis=1) for p in parts], axis=0).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def apply_radio_bandpass(audio_16k: np.ndarray) -> np.ndarray:
    if len(audio_16k) < 32:
        return audio_16k.astype(np.float32, copy=True)
    return sosfiltfilt(_RADIO_SOS_16K, audio_16k.astype(np.float64)).astype(np.float32)


def mix_snr(signal: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator | None = None) -> np.ndarray:
    sig = np.asarray(signal, dtype=np.float32)
    noi = np.asarray(noise, dtype=np.float32)
    if len(noi) == 0:
        return sig.copy()
    if len(noi) < len(sig):
        reps = int(math.ceil(len(sig) / len(noi)))
        noi = np.tile(noi, reps)
    if len(noi) > len(sig):
        start = int(rng.integers(0, len(noi) - len(sig) + 1)) if rng is not None else 0
        noi = noi[start : start + len(sig)]

    sig_rms = float(np.sqrt(np.mean(np.square(sig))))
    noi_rms = float(np.sqrt(np.mean(np.square(noi))))
    if sig_rms < 1e-7 or noi_rms < 1e-7:
        return sig.copy()

    target_noi_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    mixed = sig + noi * (target_noi_rms / noi_rms)
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)
