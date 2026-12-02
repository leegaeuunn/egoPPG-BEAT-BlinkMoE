# -*- coding: utf-8 -*-
"""BEAT 및 BEAT + BlinkMoE (egoPPG PulseFormer 위에 모듈만 추가).

BEATPulseFormer
    PulseFormer 그대로 + ConvBlock9 출력(병목 [B,64,T/4,3,8])에 BEAT DW-TCN을
    공간 위치(3x8=24)마다 시간축으로 적용. 출력 projection이 0으로 초기화되어
    학습 시작 시점에는 PulseFormer와 완전히 같은 함수다.
    state_dict 키는 BEAT 공식 구현과 같다(PulseFormer 키 + temporal_mixer.*).

BEATBlinkMoEPulseFormer
    BlinkMoE 구조(ConvBlock8 분기, expert 2벌, blink gate)에서 각 expert의
    ConvBlock9 뒤에 BEAT DW-TCN을 넣은 것.
        shared  cross_attention + ConvBlock1~7 + SAG1~4
        expert  ConvBlock8 -> ConvBlock9 -> DW-TCN -> upsample -> upsample2  (x2)
        gate    g(t) = BlinkGate(p(t))
        fusion  f = (1-g) f_normal + g f_blink   (full T)
        head    poolspa + ConvBlock10
    두 expert는 같은 RNG 상태에서 만든 BEATPulseFormer와 비트 단위로 같은 값으로
    시작한다(같은 trainer에서 만들면 BEAT 실행과 초기값이 짝을 이룸).

DW-TCN 출처: BEAT (Park & Lee, ECCV Workshop 2026),
juhapark-26.github.io@80ecc20 code/beat/src/eccvw2/temporal.py 의 비인과(non-causal)
경로를 그대로 옮김. 모듈 등록 순서/이름/초기화가 같아 가중치가 호환된다.
BEAT 코드는 아직 재사용 라이선스가 정해지지 않았으므로 공개 전 저자 확인 필요.
"""
import copy

import torch
import torch.nn as nn

from ml.models.PulseFormer import PulseFormer
from ml.models.temporal_gate import BlinkGate


# ----------------------------------------------------------------------------
# BEAT DW-TCN (eccvw2/temporal.py, causal=False 경로)
# ----------------------------------------------------------------------------
class DilatedDepthwiseTemporalBlock(nn.Module):
    """x + layer_scale * Dropout(SiLU(DWConv1d(GroupNorm(x))))"""

    def __init__(self, channels, kernel_size, dilation, dropout, layer_scale_init):
        super().__init__()
        self.channels = int(channels)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=self.channels)
        self.depthwise_conv = nn.Conv1d(self.channels, self.channels, kernel_size=kernel_size,
                                        dilation=dilation, groups=self.channels,
                                        padding=dilation * (kernel_size - 1) // 2, bias=True)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.layer_scale = nn.Parameter(torch.full((1, self.channels, 1), float(layer_scale_init)))

    def forward(self, x):
        update = self.dropout(self.activation(self.depthwise_conv(self.norm(x))))
        return x + self.layer_scale * update


class PointwiseGLU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.glu_in = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.glu_out = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x):
        value, gate = self.glu_in(self.norm(x)).chunk(2, dim=1)
        return self.glu_out(value * torch.sigmoid(gate))


class DilatedDepthwiseTCN(nn.Module):
    """[N,C,T] -> [N,C,T]. 출력 projection 0-init 이라 초기에는 항등 함수."""

    def __init__(self, channels=64, kernel_size=3, dilations=(1, 2, 4, 8), dropout=0.1, layer_scale_init=1e-3):
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilations = tuple(int(d) for d in dilations)
        self.blocks = nn.ModuleList([
            DilatedDepthwiseTemporalBlock(self.channels, self.kernel_size, d, dropout, layer_scale_init)
            for d in self.dilations])
        self.pointwise_glu = PointwiseGLU(self.channels)
        self.output_projection = nn.Conv1d(self.channels, self.channels, kernel_size=1)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    @property
    def receptive_field(self):
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    def forward(self, x):
        residual = x
        for block in self.blocks:
            x = block(x)
        return residual + self.output_projection(self.pointwise_glu(x))


def apply_per_location(mixer, features):
    """[B,C,T,H,W] -> [B*H*W,C,T] -> mixer -> [B,C,T,H,W] (공간 위치별 시간 TCN)."""
    b, c, t, h, w = features.shape
    tokens = features.permute(0, 3, 4, 1, 2).contiguous().view(b * h * w, c, t)
    return mixer(tokens).reshape(b, h, w, c, t).permute(0, 3, 4, 1, 2).contiguous()


def build_tcn(cfg):
    """cfg = config.MODEL.BEAT"""
    return DilatedDepthwiseTCN(channels=64, kernel_size=cfg.TCN_KERNEL, dilations=cfg.TCN_DILATIONS,
                               dropout=cfg.TCN_DROPOUT, layer_scale_init=cfg.TCN_LAYER_SCALE_INIT)


# ----------------------------------------------------------------------------
# BEAT = PulseFormer + bottleneck DW-TCN
# ----------------------------------------------------------------------------
class BEATPulseFormer(PulseFormer):
    def __init__(self, beat_cfg, frames=128, h=48, w=128):
        super().__init__(frames=frames, h=h, w=w)
        self.temporal_mixer = build_tcn(beat_cfg)   # PulseFormer 생성 직후 = BEAT와 같은 RNG 위치
        # PulseFormer.forward는 그대로 두고 ConvBlock9 출력만 바꾼다(BEAT 공식 구현과 같은 방식).
        self.ConvBlock9.register_forward_hook(lambda module, inputs, output: apply_per_location(self.temporal_mixer, output))


# ----------------------------------------------------------------------------
# BEAT + BlinkMoE
# ----------------------------------------------------------------------------
class BEATBlinkMoEPulseFormer(nn.Module):
    def __init__(self, beat_cfg, frames=128, h=48, w=128, gate_hidden=16, gate_layers=3,
                 gate_head='shallow', gate_mode='learned', gate_residual=False):
        super().__init__()
        self.gate_mode = gate_mode        # 'learned' | 'fixed'(g=0.5) | 'direct'(g=p)
        self.frames = frames
        base = PulseFormer(frames=frames, h=h, w=w)
        tcn = build_tcn(beat_cfg)         # BEATPulseFormer와 같은 순서로 생성 → 같은 초기값

        # --- Shared encoder ---
        self.cross_attention = base.cross_attention
        for i in range(1, 8):
            setattr(self, f'ConvBlock{i}', getattr(base, f'ConvBlock{i}'))
        for i in range(1, 5):
            setattr(self, f'SAG{i}', getattr(base, f'SpatialAttentionGate{i}'))
        self.MaxpoolSpa = base.MaxpoolSpa
        self.MaxpoolSpaTem = base.MaxpoolSpaTem

        # --- Experts: ConvBlock8,9 + DW-TCN + upsample x2 ---
        def tail():
            return nn.ModuleDict({'cb8': copy.deepcopy(base.ConvBlock8),
                                  'cb9': copy.deepcopy(base.ConvBlock9),
                                  'tcn': copy.deepcopy(tcn),
                                  'up': copy.deepcopy(base.upsample),
                                  'up2': copy.deepcopy(base.upsample2)})
        self.expert_normal = tail()
        self.expert_blink = tail()

        # --- Gate --- 전역 RNG를 건드리지 않게 생성(BEAT 실행과 dropout/데이터 난수 흐름을 맞춤)
        with torch.random.fork_rng(devices=[]):
            self.gate = BlinkGate(hidden=gate_hidden, layers=gate_layers, head=gate_head, residual=gate_residual)

        # --- Head (shared) ---
        self.poolspa = base.poolspa
        self.ConvBlock10 = base.ConvBlock10

    def _shared(self, x, imu):
        B, C, T, H, W = x.shape
        ta = self.cross_attention(imu.unsqueeze(-1), x).view(B, 1, T, 1, 1)
        x = x * ta
        x = self.ConvBlock1(x)
        x = self.SAG1(x.view(B * T, 16, H, W)).view(B, 16, T, H, W)
        x = self.MaxpoolSpa(x)
        x = self.ConvBlock3(self.ConvBlock2(x))
        x = self.SAG2(x.view(B * T, 64, H // 2, W // 2)).view(B, 64, T, H // 2, W // 2)
        x = self.MaxpoolSpaTem(x)
        x = self.ConvBlock5(self.ConvBlock4(x))
        x = self.SAG3(x.view(B * (T // 2), 64, H // 4, W // 4)).view(B, 64, T // 2, H // 4, W // 4)
        x = self.MaxpoolSpaTem(x)
        x = self.ConvBlock7(self.ConvBlock6(x))
        x = self.SAG4(x.view(B * (T // 4), 64, H // 8, W // 8)).view(B, 64, T // 4, H // 8, W // 8)
        return self.MaxpoolSpa(x)                      # [B,64,T/4,3,8]

    @staticmethod
    def _tail(exp, h):
        x = exp['cb9'](exp['cb8'](h))
        x = apply_per_location(exp['tcn'], x)
        return exp['up2'](exp['up'](x))                # [B,64,T,3,8]

    def forward(self, x, imu, p, return_gate=False):
        """x:(B,1,T,H,W)  imu:(B,T)  p:(B,T) blink 확률"""
        B, C, T, H, W = x.shape
        h = self._shared(x, imu)
        f_n = self._tail(self.expert_normal, h)
        f_b = self._tail(self.expert_blink, h)
        if self.gate_mode == 'fixed':
            g = torch.full((B, T), 0.5, device=x.device, dtype=f_n.dtype)
        elif self.gate_mode == 'direct':
            g = p.to(f_n.dtype)
        else:
            g = self.gate(p)
        gg = g.view(B, 1, T, 1, 1)
        f = (1 - gg) * f_n + gg * f_b
        out = self.ConvBlock10(self.poolspa(f)).view(B, T)
        return (out, g) if return_gate else out

    @torch.no_grad()
    def expert_divergence_percent(self):
        num = den = 0.0
        for k in self.expert_normal:
            a = torch.cat([q.flatten() for q in self.expert_normal[k].parameters()])
            b = torch.cat([q.flatten() for q in self.expert_blink[k].parameters()])
            num += (a - b).pow(2).sum().item()
            den += a.pow(2).sum().item()
        return 100.0 * (num / (den + 1e-12)) ** 0.5
