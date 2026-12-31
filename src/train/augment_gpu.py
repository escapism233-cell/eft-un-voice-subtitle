from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import firwin

ROOT = Path(os.environ.get("EFT_PIPELINE_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "src"))
from common.audio_features import (  # noqa: E402
    HOP_LENGTH,
    N_FFT,
    SAMPLE_RATE,
    WIN_LENGTH,
    WINDOW_SAMPLES,
    _HANN_WIN,
    _MEL_FB,
    compute_log_mel,
)


class LogMelFrontend(nn.Module):
    """Exact PyTorch mirror of common.audio_features.compute_log_mel on CUDA."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mel_fb", torch.from_numpy(_MEL_FB.copy()))  # (64, 257)
        win_full = np.zeros(N_FFT, dtype=np.float32)
        ws = (N_FFT - WIN_LENGTH) // 2
        win_full[ws : ws + WIN_LENGTH] = _HANN_WIN
        self.register_buffer("hann_full", torch.from_numpy(win_full))  # (512,)

    def forward(self, wavs: torch.Tensor, cmvn: bool = True) -> torch.Tensor:
        pad = N_FFT // 2
        if wavs.shape[-1] <= pad:
            padded = F.pad(wavs, (pad, pad), mode="constant")
        else:
            padded = F.pad(wavs, (pad, pad), mode="reflect")
        frames = padded.unfold(dimension=-1, size=N_FFT, step=HOP_LENGTH)
        win_frames = frames * self.hann_full.view(1, 1, -1)
        spec = torch.fft.rfft(win_frames, n=N_FFT, dim=-1)
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(power, self.mel_fb.t()).transpose(1, 2)
        log_mel = torch.log(mel.clamp_min(1e-10))
        if cmvn:
            mean = log_mel.mean(dim=(1, 2), keepdim=True)
            std = log_mel.std(dim=(1, 2), keepdim=True, unbiased=False)
            log_mel = torch.where(std > 1e-5, (log_mel - mean) / std.clamp_min(1e-5), log_mel - mean)
        return log_mel.unsqueeze(1)


def verify_feature_parity(device: str = "cuda") -> float:
    rng = np.random.default_rng(123)
    x_np = rng.normal(0.0, 0.15, size=WINDOW_SAMPLES).astype(np.float32)
    ref = compute_log_mel(x_np, cmvn=True)
    fe = LogMelFrontend().to(device)
    with torch.no_grad():
        out = fe(torch.from_numpy(x_np).unsqueeze(0).to(device), cmvn=True).squeeze(0).squeeze(0).cpu().numpy()
    diff = float(np.max(np.abs(ref - out)))
    if not np.isfinite(diff) or diff >= 1e-4:
        raise RuntimeError(f"Feature parity mismatch: max_abs_diff={diff}")
    return diff


class GPUAugmentor(nn.Module):
    """Fast batch GPU waveform & SpecAugment pipeline for Tarkov radio/combat + Chinese VoIP chat robustness."""

    def __init__(self, radio_static_bank: list[np.ndarray], radio_click_bank: list[np.ndarray]) -> None:
        super().__init__()
        # 65-tap FIR bandpass 300-3400 Hz for walkie-talkie / radio
        bp = firwin(65, [300.0, 3400.0], pass_zero=False, fs=SAMPLE_RATE).astype(np.float32)
        self.register_buffer("bp_kernel", torch.from_numpy(bp).view(1, 1, -1))

        # 33-tap FIR VoIP bandpass bank for Discord / KOOK headset mics
        voip_bands = [(150.0, 6800.0), (220.0, 5200.0)]
        voip_ks = [firwin(33, [lo, hi], pass_zero=False, fs=SAMPLE_RATE).astype(np.float32) for lo, hi in voip_bands]
        self.register_buffer("voip_kernels", torch.from_numpy(np.stack(voip_ks)).view(len(voip_ks), 1, 1, -1))

        # 33-tap FIR lowpass bank for distance attenuation (incl. 1400 Hz for distant extraction shouts)
        lp_cutoffs = [1400.0, 1800.0, 2400.0, 3200.0, 4200.0]
        lps = [firwin(33, fc, fs=SAMPLE_RATE).astype(np.float32) for fc in lp_cutoffs]
        self.register_buffer("lp_kernels", torch.from_numpy(np.stack(lps)).view(len(lps), 1, 1, -1))

        # Sparse mild reverb impulse response bank (length 1600 = 100 ms)
        ir_list = []
        for decay, delay1, delay2, delay3 in [
            (0.28, 190, 430, 820),
            (0.36, 260, 610, 1150),
            (0.22, 130, 340, 680),
        ]:
            ir = np.zeros(1600, dtype=np.float32)
            ir[0] = 1.0
            ir[delay1] = decay
            ir[delay2] = decay * 0.55
            ir[delay3] = decay * 0.30
            ir_list.append(ir[::-1].copy())
        self.register_buffer("reverb_kernels", torch.from_numpy(np.stack(ir_list)).view(len(ir_list), 1, 1, -1))

        self.radio_static_bank = radio_static_bank
        self.radio_click_bank = radio_click_bank

    def _apply_radio_fx_tensor(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any()):
            return x
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        sub = x[idx].unsqueeze(1)
        filtered = F.conv1d(sub, self.bp_kernel, padding=self.bp_kernel.shape[-1] // 2).squeeze(1)
        gain = torch.empty((len(idx), 1), device=x.device).uniform_(1.2, 3.0)
        sat_mask = (torch.rand((len(idx), 1), device=x.device) < 0.6).float()
        sat = torch.tanh(filtered * gain) / gain
        filtered = sat_mask * sat + (1.0 - sat_mask) * filtered
        orig_rms = sub.squeeze(1).square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        new_rms = filtered.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        filtered = filtered * (orig_rms / new_rms)
        out = x.clone()
        out[idx] = filtered
        return out

    def _apply_voip_fx_tensor(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Simulate Discord/KOOK VoIP mic EQ + soft-knee dynamic compression/slight distortion."""
        if not bool(mask.any()):
            return x
        out = x.clone()
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        sub = x[idx]
        orig_rms = sub.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        choice = torch.randint(0, self.voip_kernels.shape[0], (len(idx),), device=x.device)
        for ci in range(self.voip_kernels.shape[0]):
            cm = choice == ci
            if bool(cm.any()):
                k = self.voip_kernels[ci]
                sub[cm] = F.conv1d(sub[cm].unsqueeze(1), k, padding=k.shape[-1] // 2).squeeze(1)

        # Soft-knee dynamic compression (mild clipping/drive)
        drive = torch.empty((len(idx), 1), device=x.device).uniform_(1.5, 3.5)
        sub = torch.tanh(sub * drive) / drive
        new_rms = sub.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        sub = sub * (orig_rms / new_rms)
        out[idx] = sub
        return out

    def _apply_lowpass_reverb_tensor(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not bool(mask.any()):
            return x
        out = x.clone()
        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        sub = x[idx]
        choice = torch.randint(0, self.lp_kernels.shape[0], (len(idx),), device=x.device)
        for ci in range(self.lp_kernels.shape[0]):
            cm = choice == ci
            if bool(cm.any()):
                k = self.lp_kernels[ci]
                sub[cm] = F.conv1d(sub[cm].unsqueeze(1), k, padding=k.shape[-1] // 2).squeeze(1)
        rev_flag = torch.rand((len(idx),), device=x.device) < 0.5
        if bool(rev_flag.any()):
            ri = int(torch.randint(0, self.reverb_kernels.shape[0], (1,)).item())
            k = self.reverb_kernels[ri]
            s = sub[rev_flag].unsqueeze(1)
            padded = F.pad(s, (k.shape[-1] - 1, 0))
            sub[rev_flag] = F.conv1d(padded, k).squeeze(1)
        out[idx] = sub
        return out

    def forward_wave(
        self,
        wavs: torch.Tensor,
        is_target: torch.Tensor,
        bg_noises: torch.Tensor,
        has_bg_noise: torch.Tensor,
        snr_dbs: torch.Tensor,
        overlap_wavs: torch.Tensor,
        has_overlap: torch.Tensor,
        overlap_rel_dbs: torch.Tensor,
        radio_static: torch.Tensor,
        has_radio_static: torch.Tensor,
        radio_static_snrs: torch.Tensor,
        is_zh_neg: torch.Tensor | None = None,
        zh_bg_wavs: torch.Tensor | None = None,
        has_zh_bg: torch.Tensor | None = None,
        zh_bg_snrs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply GPU waveform augmentations in batch."""
        B, L = wavs.shape
        device = wavs.device
        x = wavs
        if is_zh_neg is None:
            is_zh_neg = torch.zeros(B, dtype=torch.bool, device=device)

        # 1a. Radio bandpass (p=0.35 on targets, p=0.25 on non-zh negatives, p=0.05 on zh negatives)
        radio_p = torch.where(
            is_target,
            torch.full((B,), 0.35, device=device),
            torch.where(is_zh_neg, torch.full((B,), 0.05, device=device), torch.full((B,), 0.25, device=device)),
        )
        radio_mask = torch.rand((B,), device=device) < radio_p
        x = self._apply_radio_fx_tensor(x, radio_mask)

        static_apply = has_radio_static & radio_mask
        if bool(static_apply.any()):
            s_rms = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            n_rms = radio_static.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            scale = (s_rms / (10.0 ** (radio_static_snrs.unsqueeze(-1) / 20.0))) / n_rms
            x = torch.where(static_apply.unsqueeze(-1), x + radio_static * scale, x)

        # 1b. Discord/KOOK VoIP mic EQ + soft compression on Chinese negative samples (p=0.70)
        if bool(is_zh_neg.any()):
            voip_neg_mask = is_zh_neg & (torch.rand((B,), device=device) < 0.70)
            x = self._apply_voip_fx_tensor(x, voip_neg_mask)

        # 2. Distance attenuation & mild reverb (p=0.35 on targets, p=0.20 on others)
        dist_p = torch.where(is_target, torch.full((B,), 0.35, device=device), torch.full((B,), 0.20, device=device))
        dist_mask = torch.rand((B,), device=device) < dist_p
        x = self._apply_lowpass_reverb_tensor(x, dist_mask)

        # 3a. Low-volume Chinese background voice-chat overlap on targets (Discord/KOOK + UN calls)
        if zh_bg_wavs is not None and has_zh_bg is not None and zh_bg_snrs is not None and bool(has_zh_bg.any()):
            zh_voip_mask = has_zh_bg & (torch.rand((B,), device=device) < 0.70)
            zh_proc = self._apply_voip_fx_tensor(zh_bg_wavs, zh_voip_mask)
            p_rms = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            z_rms = zh_proc.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            z_scale = (p_rms / (10.0 ** (zh_bg_snrs.unsqueeze(-1) / 20.0))) / z_rms
            x = torch.where(has_zh_bg.unsqueeze(-1), x + zh_proc * z_scale, x)

        # 3b. Non-Chinese overlapping speech mixup
        if bool(has_overlap.any()):
            p_rms = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            o_rms = overlap_wavs.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            o_scale = (p_rms / (10.0 ** (overlap_rel_dbs.unsqueeze(-1) / 20.0))) / o_rms
            x = torch.where(has_overlap.unsqueeze(-1), x + overlap_wavs * o_scale, x)

        # 4. Tarkov real background noise (gunshots/footsteps/explosions/ambient)
        if bool(has_bg_noise.any()):
            s_rms = x.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-5)
            n_rms = bg_noises.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            n_scale = (s_rms / (10.0 ** (snr_dbs.unsqueeze(-1) / 20.0))) / n_rms
            x = torch.where(has_bg_noise.unsqueeze(-1), x + bg_noises * n_scale, x)

        # 5. Gain scaling:
        #    - Targets: -18 dB to +4 dB (covers quiet distant extraction voices!)
        #    - Chinese negatives: 85% attenuated -15 dB to -3 dB (quiet Discord/KOOK), 15% -3 to +3 dB
        #    - Other reject/noise: -12 dB to +6 dB
        t_gains = torch.empty((B, 1), device=device).uniform_(-18.0, 4.0)
        z_low = torch.empty((B, 1), device=device).uniform_(-15.0, -3.0)
        z_hi = torch.empty((B, 1), device=device).uniform_(-3.0, 3.0)
        z_gains = torch.where((torch.rand((B, 1), device=device) < 0.85), z_low, z_hi)
        o_gains = torch.empty((B, 1), device=device).uniform_(-12.0, 6.0)
        gains_db = torch.where(
            is_target.unsqueeze(-1),
            t_gains,
            torch.where(is_zh_neg.unsqueeze(-1), z_gains, o_gains),
        )
        x = x * (10.0 ** (gains_db / 20.0))

        # Add subtle realistic room/game floor dither on quiet/attenuated samples (1e-4 to 5e-4 RMS)
        quiet_mask = (gains_db.squeeze(-1) <= -8.0)
        if bool(quiet_mask.any()):
            floor_rms = torch.empty((B, 1), device=device).uniform_(1e-4, 5e-4)
            dither = torch.randn_like(x) * floor_rms
            x = torch.where(quiet_mask.unsqueeze(-1), x + dither, x)

        peaks = x.abs().max(dim=-1, keepdim=True).values
        x = torch.where(peaks > 0.99, x * (0.99 / peaks.clamp_min(1e-6)), x)
        return x

    def spec_augment(self, mel: torch.Tensor, p: float = 0.80) -> torch.Tensor:
        """Apply SpecAugment (1-2 time masks 8-18 frames, 1-2 freq masks 4-10 bins) per sample."""
        B, C, F_dim, T_dim = mel.shape
        out = mel.clone()
        apply_mask = torch.rand((B,), device=mel.device) < p
        for i in torch.nonzero(apply_mask, as_tuple=False).squeeze(-1).tolist():
            n_t = int(torch.randint(1, 3, (1,)).item())
            for _ in range(n_t):
                w = int(torch.randint(8, 19, (1,)).item())
                t0 = int(torch.randint(0, max(1, T_dim - w + 1), (1,)).item())
                out[i, :, :, t0 : t0 + w] = 0.0
            n_f = int(torch.randint(1, 3, (1,)).item())
            for _ in range(n_f):
                w = int(torch.randint(4, 11, (1,)).item())
                f0 = int(torch.randint(0, max(1, F_dim - w + 1), (1,)).item())
                out[i, :, f0 : f0 + w, :] = 0.0
        return out
