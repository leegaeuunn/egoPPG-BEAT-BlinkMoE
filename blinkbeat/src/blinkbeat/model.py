"""BlinkBEAT: BlinkMoE's blink-gated experts on top of the BEAT architecture.

Topology (T = 128 frames, bottleneck = [B, 64, T/4, 3, 8])::

    shared   MITA cross_attention + ConvBlock1-7 + SpatialAttentionGate1-4
    expert e ConvBlock8 -> ConvBlock9 -> BEAT DW-TCN (per location) -> upsample -> upsample2
             (e in {normal, blink}; BlinkMoE branch point ConvBlock8)
    gate     g(t) = BlinkGate(p(t))                  (BlinkMoE gating branch)
    fusion   f = (1 - g) * f_normal + g * f_blink    at full temporal resolution
    head     poolspa + ConvBlock10 (shared)

Initialisation is derived from BEAT's own ``build_fresh_paper_model``: both
experts receive exactly BEAT's ConvBlock8/9/upsample/adapter tensors. Because
the experts are identical and the adapter output projection is zero, BlinkBEAT
computes the same function as BEAT at step 0 for any p(t) (up to the float
rounding of (1-g)f + gf). Every difference after training is therefore caused
by the MoE/gating, not by a different starting point.
"""

from __future__ import annotations

import copy
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn

from .compat import ensure_beat_importable

ensure_beat_importable()

from eccvw2 import pulseformer as beat_pulseformer  # noqa: E402
from eccvw2.base import (  # noqa: E402
    _sha256_state,
    build_fresh_paper_model,
    build_pulseformer,
    build_temporal_mixer,
    validate_temporal_mixer_config,
)
from eccvw2.pulseformer import (  # noqa: E402
    PulseFormerBottleneckDWTCN,
    PulseFormerOriginal,
)
from eccvw2.temporal import DilatedDepthwiseTCN  # noqa: E402

from .gate import BlinkGate  # noqa: E402

BEAT_MODEL_NAME = "pulseformer_bottleneck_dwtcn"
BLINKBEAT_MODEL_NAME = "blinkbeat_moe"
SUPPORTED_MODEL_NAMES = (BEAT_MODEL_NAME, BLINKBEAT_MODEL_NAME)

SHARED_MODULE_NAMES = (
    "cross_attention",
    *(f"ConvBlock{index}" for index in range(1, 8)),
    *(f"SpatialAttentionGate{index}" for index in range(1, 5)),
    "MaxpoolSpa",
    "MaxpoolSpaTem",
    "poolspa",
    "ConvBlock10",
)
EXPERT_MODULE_NAMES = ("ConvBlock8", "ConvBlock9", "upsample", "upsample2")
EXPERT_NAMES = ("normal", "blink")
GATE_MODES = ("learned", "fixed", "direct")
ADAPTER_SHARING = ("per_expert", "shared")

DEFAULT_GATE = {
    # egoPPG-BlinkMoE ml/config.py defaults (the configuration it was run with).
    "mode": "learned",
    "hidden": 16,
    "layers": 3,
    "kernel": 3,
    "head": "shallow",
    "residual": False,
}


def _bottleneck_tokens(features: torch.Tensor) -> torch.Tensor:
    return PulseFormerBottleneckDWTCN.reshape_bottleneck_tokens(features)


def _restore_tokens(tokens: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    return PulseFormerBottleneckDWTCN.restore_bottleneck_features(tokens, shape)


class BlinkBEAT(nn.Module):
    """Blink-gated two-expert BEAT. ``forward(video, imu, blink)``."""

    consumes_blink = True
    temporal_insertion_point = "encoder_bottleneck"

    def __init__(
        self,
        backbone: nn.Module,
        adapter: DilatedDepthwiseTCN,
        gate: BlinkGate | None,
        *,
        frames: int,
        adapter_sharing: str = "per_expert",
        gate_mode: str = "learned",
    ) -> None:
        super().__init__()
        if adapter_sharing not in ADAPTER_SHARING:
            raise ValueError(f"adapter_sharing must be one of {ADAPTER_SHARING}")
        if gate_mode not in GATE_MODES:
            raise ValueError(f"gate.mode must be one of {GATE_MODES}")
        if (gate_mode == "learned") != (gate is not None):
            raise ValueError("A BlinkGate module is required iff gate.mode == 'learned'")
        for name, module in backbone.named_modules():
            # Deep-copying a module whose hook is a bound method would also copy
            # the hook owner (e.g. a second BEAT adapter). Refuse hooked inputs.
            if module._forward_hooks or module._forward_pre_hooks:
                raise ValueError(f"Backbone module {name!r} carries hooks; pass a hookless backbone")
        self.frames = int(frames)
        self.adapter_sharing = adapter_sharing
        self.gate_mode = gate_mode

        for name in SHARED_MODULE_NAMES:
            self.add_module(name, getattr(backbone, name))

        def expert_tail() -> nn.ModuleDict:
            tail = nn.ModuleDict(
                {name: copy.deepcopy(getattr(backbone, name)) for name in EXPERT_MODULE_NAMES}
            )
            if adapter_sharing == "per_expert":
                tail["temporal_mixer"] = copy.deepcopy(adapter)
            return tail

        self.experts = nn.ModuleDict({name: expert_tail() for name in EXPERT_NAMES})
        self.temporal_mixer = adapter if adapter_sharing == "shared" else None
        self.gate = gate

    # ------------------------------------------------------------------ parts
    def encode(self, x: torch.Tensor, imu: torch.Tensor) -> torch.Tensor:
        """Upstream PulseFormer.forward up to (excluding) ConvBlock8, verbatim."""

        batch, _, length, height, width = x.shape
        imu = imu.unsqueeze(-1)
        ta_weights = self.cross_attention(imu, x)
        ta_weights = ta_weights.view(batch, 1, length, 1, 1)
        x = x * ta_weights

        x = self.ConvBlock1(x)
        x = self.SpatialAttentionGate1(x.view(batch * length, 16, height, width)).view(
            batch, 16, length, height, width
        )
        x = self.MaxpoolSpa(x)

        x = self.ConvBlock2(x)
        x = self.ConvBlock3(x)
        x = self.SpatialAttentionGate2(
            x.view(batch * length, 64, height // 2, width // 2)
        ).view(batch, 64, length, height // 2, width // 2)
        x = self.MaxpoolSpaTem(x)

        x = self.ConvBlock4(x)
        x = self.ConvBlock5(x)
        x = self.SpatialAttentionGate3(
            x.view(batch * (length // 2), 64, height // 4, width // 4)
        ).view(batch, 64, length // 2, height // 4, width // 4)
        x = self.MaxpoolSpaTem(x)

        x = self.ConvBlock6(x)
        x = self.ConvBlock7(x)
        x = self.SpatialAttentionGate4(
            x.view(batch * (length // 4), 64, height // 8, width // 8)
        ).view(batch, 64, length // 4, height // 8, width // 8)
        return self.MaxpoolSpa(x)

    def adapter_for(self, expert: str) -> DilatedDepthwiseTCN:
        if self.adapter_sharing == "shared":
            return self.temporal_mixer
        return self.experts[expert]["temporal_mixer"]

    def expert_features(self, expert: str, h: torch.Tensor) -> torch.Tensor:
        tail = self.experts[expert]
        z = tail["ConvBlock9"](tail["ConvBlock8"](h))
        tokens = _bottleneck_tokens(z)
        z = _restore_tokens(self.adapter_for(expert)(tokens), z.shape)
        return tail["upsample2"](tail["upsample"](z))

    def gate_values(self, blink: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        if self.gate_mode == "fixed":
            return torch.full_like(blink, 0.5, dtype=dtype)
        if self.gate_mode == "direct":
            return blink.clamp(0.0, 1.0).to(dtype)
        return self.gate(blink.to(dtype))

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        x: torch.Tensor,
        imu: torch.Tensor,
        blink: torch.Tensor,
        return_gate: bool = False,
    ):
        if x.ndim != 5:
            raise ValueError(f"Expected video [B,C,T,H,W], got {tuple(x.shape)}")
        batch, _, length, _, _ = x.shape
        if tuple(blink.shape) != (batch, length):
            raise ValueError(
                f"Expected blink [B,T]=({batch},{length}), got {tuple(blink.shape)}"
            )
        h = self.encode(x, imu)
        f_normal = self.expert_features("normal", h)
        f_blink = self.expert_features("blink", h)
        if f_normal.shape[2] != length:
            raise RuntimeError(f"Expert output length {f_normal.shape[2]} != {length}")
        g = self.gate_values(blink, f_normal.dtype)
        gg = g.view(batch, 1, length, 1, 1)
        fused = (1.0 - gg) * f_normal + gg * f_blink
        out = self.ConvBlock10(self.poolspa(fused)).view(-1, length)
        return (out, g) if return_gate else out

    # ------------------------------------------------------------- analysis
    def beat_equivalent_state(self, expert: str = "normal") -> dict[str, torch.Tensor]:
        """State dict of one expert path in BEAT's key layout (gate excluded)."""

        if expert not in EXPERT_NAMES:
            raise ValueError(f"expert must be one of {EXPERT_NAMES}")
        mapped: dict[str, torch.Tensor] = {}
        for key, value in self.state_dict().items():
            if key.startswith("experts."):
                _, owner, rest = key.split(".", 2)
                if owner == expert:
                    mapped[rest] = value
            elif not key.startswith("gate."):
                mapped[key] = value
        return mapped

    @torch.no_grad()
    def expert_divergence_percent(self) -> float:
        """100 * ||theta_blink - theta_normal|| / ||theta_normal|| over expert tails."""

        numerator = denominator = 0.0
        normal = dict(self.experts["normal"].named_parameters())
        for name, blink_parameter in self.experts["blink"].named_parameters():
            normal_parameter = normal[name]
            numerator += float((blink_parameter - normal_parameter).double().pow(2).sum())
            denominator += float(normal_parameter.double().pow(2).sum())
        return 100.0 * (numerator / (denominator + 1e-12)) ** 0.5


def model_forward(
    model: nn.Module,
    video: torch.Tensor,
    imu: torch.Tensor,
    blink: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Uniform call for BEAT (ignores blink) and BlinkBEAT. Returns (pred, gate)."""

    if getattr(model, "consumes_blink", False):
        return model(video, imu, blink, return_gate=True)
    return model(video, imu), None


# ---------------------------------------------------------------- builders
def _beat_model_config(model_config: dict[str, Any]) -> dict[str, Any]:
    return {"name": BEAT_MODEL_NAME, "temporal_mixer": copy.deepcopy(model_config["temporal_mixer"])}


def resolve_moe_config(model_config: dict[str, Any]) -> dict[str, Any]:
    moe = copy.deepcopy(model_config.get("moe") or {})
    unknown = sorted(set(moe) - {"branch_point", "adapter_sharing", "gate"})
    if unknown:
        raise ValueError(f"Unknown model.moe keys: {unknown}")
    branch_point = moe.get("branch_point", "ConvBlock8")
    if branch_point != "ConvBlock8":
        raise ValueError("Only the BlinkMoE branch point ConvBlock8 is implemented")
    gate = {**DEFAULT_GATE, **(moe.get("gate") or {})}
    unknown_gate = sorted(set(gate) - set(DEFAULT_GATE))
    if unknown_gate:
        raise ValueError(f"Unknown model.moe.gate keys: {unknown_gate}")
    if gate["mode"] not in GATE_MODES:
        raise ValueError(f"model.moe.gate.mode must be one of {GATE_MODES}")
    sharing = moe.get("adapter_sharing", "per_expert")
    if sharing not in ADAPTER_SHARING:
        raise ValueError(f"model.moe.adapter_sharing must be one of {ADAPTER_SHARING}")
    return {"branch_point": branch_point, "adapter_sharing": sharing, "gate": gate}


def validate_model_config(model_config: dict[str, Any]) -> None:
    name = model_config.get("name")
    if name not in SUPPORTED_MODEL_NAMES:
        raise ValueError(f"model.name must be one of {SUPPORTED_MODEL_NAMES}, got {name!r}")
    mixer = model_config["temporal_mixer"]
    validate_temporal_mixer_config(mixer)
    if mixer.get("type") != "dilated_depthwise_tcn" or mixer.get("insertion_point") != "encoder_bottleneck":
        raise ValueError("Both BEAT and BlinkBEAT require the BEAT bottleneck DW-TCN")
    if name == BLINKBEAT_MODEL_NAME:
        resolve_moe_config(model_config)
    elif model_config.get("moe") is not None:
        raise ValueError("model.moe is only valid for blinkbeat_moe")


def _hookless_original(frames: int) -> nn.Module:
    """Upstream PulseFormer without hooks or ImageNet download (weights loaded later)."""

    original_resnet18 = beat_pulseformer.models.resnet18

    def uninitialized_resnet18(*args: Any, **kwargs: Any) -> nn.Module:
        del args, kwargs
        return original_resnet18(weights=None)

    with patch.object(beat_pulseformer.models, "resnet18", side_effect=uninitialized_resnet18):
        return PulseFormerOriginal(frames=frames, temporal_mixer=nn.Identity())


def _make_gate(gate_config: dict[str, Any]) -> BlinkGate | None:
    if gate_config["mode"] != "learned":
        return None
    return BlinkGate(
        hidden=int(gate_config["hidden"]),
        layers=int(gate_config["layers"]),
        kernel=int(gate_config["kernel"]),
        head=str(gate_config["head"]),
        residual=bool(gate_config["residual"]),
    )


def build_architecture(model_config: dict[str, Any], *, frames: int) -> nn.Module:
    """Architecture only, for loading trained weights (no ImageNet, no init audit)."""

    validate_model_config(model_config)
    if model_config["name"] == BEAT_MODEL_NAME:
        return build_pulseformer(model_config, frames=frames)
    moe = resolve_moe_config(model_config)
    backbone = _hookless_original(frames)
    adapter = build_temporal_mixer(model_config["temporal_mixer"], int(backbone.ConvBlock9[0].out_channels))
    return BlinkBEAT(
        backbone,
        adapter,
        _make_gate(moe["gate"]),
        frames=frames,
        adapter_sharing=moe["adapter_sharing"],
        gate_mode=moe["gate"]["mode"],
    )


def build_paper_model(
    model_config: dict[str, Any],
    *,
    frames: int,
    initialization_seed: int,
    imagenet_cache_path: str | None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build BEAT (official builder) or BlinkBEAT (derived from that exact BEAT)."""

    validate_model_config(model_config)
    beat_model, beat_audit = build_fresh_paper_model(
        model_config=_beat_model_config(model_config),
        frames=frames,
        initialization_seed=initialization_seed,
        imagenet_cache_path=imagenet_cache_path,
    )
    beat_audit = beat_audit.to_dict()
    if model_config["name"] == BEAT_MODEL_NAME:
        return beat_model, {"architecture": BEAT_MODEL_NAME, "beat_initialization": beat_audit}

    moe = resolve_moe_config(model_config)
    gate_config = moe["gate"]
    beat_state = beat_model.state_dict()
    mixer_prefix = "temporal_mixer."
    # Construct skeletons in an isolated RNG scope so the global RNG stream
    # (dropout, augmentation) is identical to a BEAT run with the same seed.
    with torch.random.fork_rng(devices=[]):
        backbone = _hookless_original(frames)
        adapter = build_temporal_mixer(model_config["temporal_mixer"], int(backbone.ConvBlock9[0].out_channels))
    backbone.load_state_dict(
        {key: value for key, value in beat_state.items() if not key.startswith(mixer_prefix)},
        strict=True,
    )
    adapter.load_state_dict(
        {key[len(mixer_prefix):]: value for key, value in beat_state.items() if key.startswith(mixer_prefix)},
        strict=True,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(initialization_seed))
        gate = _make_gate(gate_config)
    model = BlinkBEAT(
        backbone,
        adapter,
        gate,
        frames=frames,
        adapter_sharing=moe["adapter_sharing"],
        gate_mode=gate_config["mode"],
    )

    # Fail closed unless every expert path is bit-identical to BEAT's init.
    keys = tuple(sorted(beat_state))
    beat_hash = _sha256_state(beat_state, keys)
    expert_hashes = {}
    for expert in EXPERT_NAMES:
        mapped = model.beat_equivalent_state(expert)
        if set(mapped) != set(beat_state):
            raise RuntimeError(
                f"Expert {expert!r} key layout differs from BEAT: "
                f"missing={sorted(set(beat_state) - set(mapped))[:5]}, "
                f"extra={sorted(set(mapped) - set(beat_state))[:5]}"
            )
        expert_hashes[expert] = _sha256_state(mapped, keys)
        if expert_hashes[expert] != beat_hash:
            raise RuntimeError(f"Expert {expert!r} is not bit-identical to the BEAT initialisation")
    del beat_model
    return model, {
        "architecture": BLINKBEAT_MODEL_NAME,
        "moe": moe,
        "beat_initialization": beat_audit,
        "beat_state_sha256": beat_hash,
        "expert_state_sha256": expert_hashes,
        "experts_bit_identical_to_beat_at_init": True,
    }


def parameter_audit(model: nn.Module) -> dict[str, Any]:
    def count(module: nn.Module | None) -> int:
        return 0 if module is None else sum(parameter.numel() for parameter in module.parameters())

    total = count(model)
    if not isinstance(model, BlinkBEAT):
        adapter = count(model.temporal_mixer)
        return {
            "total_parameters": total,
            "adapter_parameters": adapter,
            "backbone_parameters": total - adapter,
        }
    tail_only = sum(
        count(model.experts["normal"][name]) for name in EXPERT_MODULE_NAMES
    )
    adapters = (
        count(model.temporal_mixer)
        if model.adapter_sharing == "shared"
        else sum(count(model.experts[name]["temporal_mixer"]) for name in EXPERT_NAMES)
    )
    gate = count(model.gate)
    beat_equivalent = total - tail_only - gate - (adapters // 2 if model.adapter_sharing == "per_expert" else 0)
    return {
        "total_parameters": total,
        "expert_tail_parameters_each": tail_only,
        "adapter_parameters_total": adapters,
        "gate_parameters": gate,
        "beat_equivalent_parameters": beat_equivalent,
        "extra_parameters_vs_beat": total - beat_equivalent,
        "extra_percent_vs_beat": 100.0 * (total - beat_equivalent) / beat_equivalent,
    }


@torch.no_grad()
def probe_shapes(model: nn.Module, video: torch.Tensor, imu: torch.Tensor, blink: torch.Tensor) -> dict[str, Any]:
    """One eval-mode forward recording the real bottleneck / adapter shapes."""

    observed: dict[str, list[int]] = {}
    handles = []

    def capture(name: str):
        def hook(module, inputs, output):
            del module
            observed[f"{name}_input"] = list(inputs[0].shape)
            observed[name] = list(output.shape)

        return hook

    if isinstance(model, BlinkBEAT):
        handles.append(model.experts["normal"]["ConvBlock9"].register_forward_hook(capture("bottleneck")))
        handles.append(model.adapter_for("normal").register_forward_hook(capture("temporal_mixer")))
        handles.append(model.experts["normal"]["upsample2"].register_forward_hook(capture("expert_output")))
    else:
        handles.append(model.ConvBlock9.register_forward_hook(capture("bottleneck")))
        handles.append(model.temporal_mixer.register_forward_hook(capture("temporal_mixer")))
        handles.append(model.upsample2.register_forward_hook(capture("expert_output")))
    was_training = model.training
    model.eval()
    try:
        prediction, gate = model_forward(model, video, imu, blink)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    adapter = model.adapter_for("normal") if isinstance(model, BlinkBEAT) else model.temporal_mixer
    tokens = observed["temporal_mixer_input"][2]
    return {
        "input_shape": list(video.shape),
        "bottleneck_shape": observed["bottleneck"],
        "temporal_mixer_token_shape": observed["temporal_mixer_input"],
        "expert_output_shape": observed["expert_output"],
        "output_shape": list(prediction.shape),
        "gate_shape": None if gate is None else list(gate.shape),
        "adapter_receptive_field_tokens": adapter.receptive_field,
        "adapter_coverage_ratio": adapter.coverage_ratio(tokens),
        "gate_receptive_field_frames": (
            model.gate.encoder.receptive_field if isinstance(model, BlinkBEAT) and model.gate is not None else None
        ),
    }
