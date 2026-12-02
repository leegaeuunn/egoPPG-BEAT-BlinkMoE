"""Blink gate p(t) -> g(t), ported unchanged from egoPPG-BlinkMoE.

Source: leegaeuunn/egoPPG-BlinkMoE@36f722f, ``ml/models/temporal_gate.py``.
Only comments were translated; layers, defaults and initialization are identical
so that BlinkMoE results and BlinkBEAT results use the same gating branch.

Input  p(t): (B, T) or (B, 1, T) blink probability, T is never reduced.
Output g(t): (B, T) in [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):
    """p(t) (B,1,T) -> temporal features (B,hidden,T) with a dilated Conv1d stack.

    layers=L, kernel=3 -> dilations 1..2^(L-1), RF = 1 + 2 * sum(dilations).
    Non-causal symmetric padding keeps T.
    """

    def __init__(self, in_ch: int = 1, hidden: int = 32, layers: int = 4, kernel: int = 3):
        super().__init__()
        blocks, channels = [], in_ch
        for index in range(layers):
            dilation = 2 ** index
            padding = dilation * (kernel - 1) // 2
            blocks += [
                nn.Conv1d(channels, hidden, kernel, padding=padding, dilation=dilation),
                nn.BatchNorm1d(hidden),
                nn.ReLU(),
            ]
            channels = hidden
        self.net = nn.Sequential(*blocks)
        self.out_ch = hidden
        self.receptive_field = 1 + (kernel - 1) * sum(2 ** i for i in range(layers))

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.net(p)


class GatingNetwork(nn.Module):
    """(B,C,T) -> g(t) (B,T). head='shallow': Conv(C->1); 'deep': Conv(C->16)+ReLU+Conv(16->1)."""

    def __init__(self, in_ch: int, hidden: int = 16, head: str = "deep"):
        super().__init__()
        if head == "shallow":
            self.net = nn.Conv1d(in_ch, 1, 1)
        elif head == "deep":
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, hidden, 1), nn.ReLU(), nn.Conv1d(hidden, 1, 1)
            )
        else:
            raise ValueError(f"Unknown gate head {head!r}")

    def logits(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat).squeeze(1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.logits(feat))


class BlinkGate(nn.Module):
    """Temporal encoder -> gating net -> sigmoid.

    residual=True computes g = sigmoid(logit(p) + net(p)) with the last conv
    zero-initialised, so g == p exactly at initialisation.
    """

    def __init__(
        self,
        hidden: int = 32,
        layers: int = 4,
        kernel: int = 3,
        head: str = "deep",
        residual: bool = False,
    ):
        super().__init__()
        self.encoder = TemporalEncoder(1, hidden, layers, kernel)
        self.gate = GatingNetwork(self.encoder.out_ch, head=head)
        self.residual = bool(residual)
        if self.residual:
            last = self.gate.net if isinstance(self.gate.net, nn.Conv1d) else self.gate.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        if p.dim() == 2:
            p = p.unsqueeze(1)
        z = self.gate.logits(self.encoder(p))
        if self.residual:
            pc = p.squeeze(1).clamp(1e-4, 1 - 1e-4)
            z = torch.logit(pc) + z
        return torch.sigmoid(z)
