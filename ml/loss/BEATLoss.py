# -*- coding: utf-8 -*-
"""BEAT 학습 손실:  L = L_wave + 0.1 * L_spec + lambda(step) * L_MPPL

- L_wave : batch 전체(BxT) z-정규화 후 MSE. egoPPG PulseFormerTrainer의 손실과 같다.
- L_spec : 0.7-2.8 Hz 대역 log-power 분포의 Jensen-Shannon divergence.
- L_MPPL : Multi-Lag Pulse-Phase Progression Loss (BEAT 코드에서는 'cpv').
           cumsum -> detrend -> 공식 Butterworth filtfilt -> Hilbert 위상 증분 비교.
- lambda : 5 epoch 동안 0, 이후 10 epoch 동안 step 단위로 0 -> 0.5 선형 증가.

출처: BEAT (juhapark-26.github.io@80ecc20) code/beat/src/eccvw2/losses.py 의
batch_global_waveform_mse / physiological_band_spectral_js / official_filtfilt_matrix /
cardiac_phase_velocity_loss 를 수식 그대로 옮김(입력 검증 코드만 생략).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt


def z_normalize(x, eps=1e-8):
    return (x - torch.mean(x)) / torch.std(x).clamp_min(eps)


def waveform_loss(pred, label, eps=1e-8):
    return F.mse_loss(z_normalize(pred, eps), z_normalize(label, eps))


def spectral_js_loss(pred, label, fs, band_hz, n_fft, temperature=1.0, power_eps=1e-8):
    time = pred.shape[-1]
    window = torch.hann_window(time, periodic=True, dtype=pred.dtype, device=pred.device)
    pred_fft = torch.fft.rfft((pred - pred.mean(dim=-1, keepdim=True)) * window, n=n_fft, dim=-1)
    label_fft = torch.fft.rfft((label - label.mean(dim=-1, keepdim=True)) * window, n=n_fft, dim=-1)
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(fs), device=pred.device)
    band = (freqs >= band_hz[0]) & (freqs <= band_hz[1])
    log_p = torch.log_softmax(torch.log(pred_fft.abs().square()[..., band] + power_eps) / temperature, dim=-1)
    log_q = torch.log_softmax(torch.log(label_fft.abs().square()[..., band] + power_eps) / temperature, dim=-1)
    p, q = log_p.exp(), log_q.exp()
    log_m = torch.log((0.5 * (p + q)).clamp_min(power_eps))
    js = 0.5 * (p * (log_p - log_m)).sum(dim=-1) + 0.5 * (q * (log_q - log_m)).sum(dim=-1)
    return js.mean().clamp_min(0.0)


def filtfilt_matrix(length, fs, band_hz, order=4):
    """공식 평가와 같은 4차 Butterworth band-pass + filtfilt 를 선형 행렬로."""
    b, a = butter(order, [band_hz[0] / fs * 2.0, band_hz[1] / fs * 2.0], btype='bandpass')
    return torch.from_numpy(np.ascontiguousarray(filtfilt(b, a, np.eye(length), axis=-1)))


def _detrend(x):
    centered = x - x.mean(dim=-1, keepdim=True)
    t = torch.linspace(-1.0, 1.0, x.shape[-1], dtype=x.dtype, device=x.device)
    slope = (centered * t).sum(dim=-1, keepdim=True) / t.square().sum().clamp_min(torch.finfo(x.dtype).eps)
    return centered - slope * t


def _analytic(x):
    time = x.shape[-1]
    h = torch.zeros(time, dtype=x.dtype, device=x.device)
    h[0] = 1.0
    if time % 2 == 0:
        h[1:time // 2] = 2.0
        h[time // 2] = 1.0
    else:
        h[1:(time + 1) // 2] = 2.0
    return torch.fft.ifft(torch.fft.fft(x, dim=-1) * h, dim=-1)


def mppl_loss(pred, label, matrix, crop=27, lags=(1, 2, 4), analytic_eps=1e-2, increment_eps=1e-2,
              scale_eps=1e-8, envelope_cap=2.0):
    pred_pulse = -_detrend(torch.cumsum(pred, dim=-1)) @ matrix
    label_pulse = -_detrend(torch.cumsum(label, dim=-1)) @ matrix
    pa, la = _analytic(pred_pulse), _analytic(label_pulse)
    if crop:
        pa, la = pa[:, crop:-crop], la[:, crop:-crop]
    rms = torch.sqrt(la.abs().square().mean(dim=-1, keepdim=True) + scale_eps).detach()
    pa, la = pa / rms, la / rms
    p_phasor = pa / torch.sqrt(pa.abs().square() + analytic_eps)
    l_phasor = la / torch.sqrt(la.abs().square() + analytic_eps)
    envelope = la.abs().detach()
    losses = []
    for lag in lags:
        p_inc = p_phasor[:, lag:] * p_phasor[:, :-lag].conj()
        l_inc = l_phasor[:, lag:] * l_phasor[:, :-lag].conj()
        p_vel = p_inc / torch.sqrt(p_inc.abs().square() + increment_eps)
        l_vel = l_inc / torch.sqrt(l_inc.abs().square() + increment_eps)
        conf = torch.sqrt(envelope[:, lag:] * envelope[:, :-lag] + scale_eps)
        conf = (conf / (conf.mean(dim=-1, keepdim=True) + scale_eps)).clamp(max=envelope_cap)
        err = 0.5 * (p_vel - l_vel).abs().square()
        losses.append(((conf * err).sum(dim=-1) / (conf.sum(dim=-1) + scale_eps)).mean())
    return torch.stack(losses).mean().clamp_min(0.0)


class BEATLoss(nn.Module):
    """cfg = config.MODEL.BEAT"""

    def __init__(self, cfg, fs, length):
        super().__init__()
        self.cfg = cfg
        self.fs = float(fs)
        self.band = [float(v) for v in cfg.BAND_HZ]
        self.register_buffer('mppl_matrix', filtfilt_matrix(length, self.fs, self.band, cfg.MPPL_FILTER_ORDER).float(),
                             persistent=False)

    def mppl_weight(self, step, steps_per_epoch):
        warmup = self.cfg.MPPL_WARMUP_EPOCHS * steps_per_epoch
        ramp = self.cfg.MPPL_RAMP_EPOCHS * steps_per_epoch
        if step < warmup:
            return 0.0
        if step < warmup + ramp:
            return self.cfg.MPPL_WEIGHT * (step - warmup + 1) / ramp
        return float(self.cfg.MPPL_WEIGHT)

    def forward(self, pred, label, mppl_weight):
        terms = {'waveform': waveform_loss(pred, label)}
        total = terms['waveform']
        if self.cfg.SPECTRAL_WEIGHT > 0:
            terms['spectral'] = spectral_js_loss(pred, label, self.fs, self.band, n_fft=pred.shape[-1])
            total = total + self.cfg.SPECTRAL_WEIGHT * terms['spectral']
        if mppl_weight > 0:
            terms['mppl'] = mppl_loss(pred, label, self.mppl_matrix, crop=self.cfg.MPPL_EDGE_CROP,
                                      lags=tuple(self.cfg.MPPL_LAGS))
            total = total + mppl_weight * terms['mppl']
        terms['total'] = total
        return terms
