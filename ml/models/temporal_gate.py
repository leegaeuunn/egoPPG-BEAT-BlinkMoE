# -*- coding: utf-8 -*-
"""게이팅 브랜치: blink 확률 p(t) → time-wise gate g(t).
입력 p(t): (B, 1, T)  (T=128, 채널 1)  — 영상/ppg는 안 들어감
출력 g(t): (B, T) ∈ [0,1]  — 곱하기 직전 (B,T,1)로 broadcast
T는 절대 축소하지 않음(비인과 dilated Conv1D, padding='same').
"""
import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """p(t) (B,1,T) → 시간 특징 (B,hidden,T). dilated Conv1D 스택.
    layers=4, kernel=3 → receptive field ≈ 1+2*(1+2+4+8)=31프레임 ≈ 1.0s (blink onset~recovery 포착).
    더 긴 문맥(~2s)이 필요하면 layers=5 (dilation 16, RF≈63프레임)."""
    def __init__(self, in_ch=1, hidden=32, layers=4, kernel=3):
        super().__init__()
        blocks, c = [], in_ch
        for i in range(layers):
            d = 2 ** i
            pad = d * (kernel - 1) // 2          # 대칭 padding = 'same' (비인과, T 보존)
            blocks += [nn.Conv1d(c, hidden, kernel, padding=pad, dilation=d),
                       nn.BatchNorm1d(hidden), nn.ReLU()]
            c = hidden
        self.net = nn.Sequential(*blocks)
        self.out_ch = hidden

    def forward(self, p):        # p: (B,1,T)
        return self.net(p)       # (B,hidden,T)


class GatingNetwork(nn.Module):
    """시간 특징 (B,C,T) → g(t) (B,T) ∈ [0,1].
    head='deep': Conv(C→16)+ReLU+Conv(16→1)  |  head='shallow': Conv(C→1)"""
    def __init__(self, in_ch, hidden=16, head='deep'):
        super().__init__()
        if head == 'shallow':
            self.net = nn.Conv1d(in_ch, 1, 1)
        else:
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, hidden, 1), nn.ReLU(),
                nn.Conv1d(hidden, 1, 1),
            )

    def logits(self, feat):                      # (B,C,T) → (B,T), sigmoid 전 값
        return self.net(feat).squeeze(1)

    def forward(self, feat):                     # (B,C,T)
        return torch.sigmoid(self.logits(feat))  # (B,T)


class BlinkGate(nn.Module):
    """게이팅 브랜치 전체: p(t) → g(t).  (Temporal Encoder → Gating Net → Sigmoid)
    layers → dilation [1,2,4,...] (2^i), receptive field = 1 + 2*Σdilation.
    이 모듈은 가중치 g만 만든다. 두 expert의 융합은 BlinkMoEPulseFormer.forward에서 수행.

    residual=True 이면  g = sigmoid(logit(p) + net(p))  로 계산한다.
    마지막 conv를 0으로 초기화하므로 학습 시작 시점에 g = p 가 정확히 성립하고,
    net(p)는 'p를 어떻게 보정할지'만 학습한다(블링크 onset 번짐 / recovery 지연).
    warm-start 보조손실과 목적이 같지만, 손실 항이 아니라 구조라서
    하이퍼파라미터가 없고 학습이 진행돼도 p로부터 표류하지 않는다."""
    def __init__(self, hidden=32, layers=4, kernel=3, head='deep', residual=False):
        super().__init__()
        self.encoder = TemporalEncoder(1, hidden, layers, kernel)
        self.gate = GatingNetwork(self.encoder.out_ch, head=head)
        self.residual = residual
        if residual:
            last = self.gate.net if isinstance(self.gate.net, nn.Conv1d) else self.gate.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, p):                    # p: (B,1,T) 또는 (B,T)
        if p.dim() == 2:
            p = p.unsqueeze(1)               # (B,T) → (B,1,T)
        z = self.gate.logits(self.encoder(p))            # (B,T) 로짓
        if self.residual:
            pc = p.squeeze(1).clamp(1e-4, 1 - 1e-4)      # logit 발산 방지
            z = torch.logit(pc) + z
        return torch.sigmoid(z)              # (B,T)
