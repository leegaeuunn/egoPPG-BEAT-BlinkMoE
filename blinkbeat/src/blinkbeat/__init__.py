"""BlinkBEAT: egoPPG-BlinkMoE blink-gated experts on the BEAT architecture."""

from .compat import ensure_beat_importable

ensure_beat_importable()

from .gate import BlinkGate  # noqa: E402
from .model import BlinkBEAT, build_paper_model, model_forward  # noqa: E402

__all__ = ["BlinkBEAT", "BlinkGate", "build_paper_model", "model_forward"]
