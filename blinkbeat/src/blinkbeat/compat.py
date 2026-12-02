"""Pinned dependency on the BEAT release (package ``eccvw2``).

BlinkBEAT reuses BEAT's backbone loader, DW-TCN adapter, losses, data split,
optimizer policy and official HR evaluator *unchanged*. Any drift in those
sources would silently change the baseline, so the files are hash-pinned.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import sys
from pathlib import Path

BEAT_REPOSITORY = "https://github.com/juhapark-26/juhapark-26.github.io"
BEAT_COMMIT = "80ecc20"
BEAT_SUBDIRECTORY = "code/beat"

BEAT_SOURCE_SHA256 = {
    "base.py": "605e454db5bcb2b2c03493986812b30937b1ae0e7d41c0eb505728fa77b4f934",
    "data.py": "019a909aea966e87d469a4cd1a533bdbe7e9b186daebb453fd93e57d8281ec58",
    "e2e_training.py": "dcd10ba8a03f9fab6ce0e3893d3fac48d76398795c664f9260f5207f16bb1e59",
    "evaluation.py": "00100fc7d6efe7c7a6095294727351538bca9e308336367c75ddd72f5e3e59f3",
    "losses.py": "a339f874fb63735b081be323ce2baa550403ccf9bc12ed0bea7eddf5afef3514",
    "pulseformer.py": "733ee849f8a44cadf59cd531c48b4529f8f4e8760793dc70e86515901cd752b9",
    "temporal.py": "1305e01795d68ffe1e7112f6480690d2bd08cc0e4aa907809339857f32a00cb0",
    "training.py": "58e1d5649979365873cd9aa51b749d709e35e58c035ba29ff4f718fd22c4ed35",
}

ALLOW_DRIFT_ENV = "BLINKBEAT_ALLOW_BEAT_DRIFT"
BEAT_ROOT_ENV = "BLINKBEAT_BEAT_ROOT"


def ensure_beat_importable() -> None:
    """Import ``eccvw2`` from the environment or from ``$BLINKBEAT_BEAT_ROOT/src``."""

    try:
        importlib.import_module("eccvw2")
        return
    except ImportError:
        pass
    root = os.environ.get(BEAT_ROOT_ENV)
    if root:
        source = Path(root).expanduser().resolve() / "src"
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        try:
            importlib.import_module("eccvw2")
            return
        except ImportError:
            pass
    raise ImportError(
        "BEAT (package `eccvw2`) is not importable. Clone "
        f"{BEAT_REPOSITORY} at {BEAT_COMMIT}, then either "
        f"`pip install -e <clone>/{BEAT_SUBDIRECTORY}` or set "
        f"{BEAT_ROOT_ENV}=<clone>/{BEAT_SUBDIRECTORY}."
    )


def beat_source_hashes() -> dict[str, str]:
    ensure_beat_importable()
    package_dir = Path(importlib.import_module("eccvw2").__file__).resolve().parent
    return {
        name: hashlib.sha256((package_dir / name).read_bytes()).hexdigest()
        for name in sorted(BEAT_SOURCE_SHA256)
    }


def verify_beat_sources() -> dict[str, object]:
    """Fail closed when the installed BEAT differs from the pinned release."""

    observed = beat_source_hashes()
    drift = sorted(
        name for name, digest in observed.items() if digest != BEAT_SOURCE_SHA256[name]
    )
    allowed = os.environ.get(ALLOW_DRIFT_ENV) == "1"
    if drift and not allowed:
        raise RuntimeError(
            f"Installed BEAT sources differ from {BEAT_COMMIT}: {drift}. The BEAT "
            "baseline would no longer be the published one. Use a clean checkout "
            f"or set {ALLOW_DRIFT_ENV}=1 to proceed knowingly (recorded in audits)."
        )
    return {
        "beat_repository": BEAT_REPOSITORY,
        "beat_commit": BEAT_COMMIT,
        "beat_source_sha256": observed,
        "beat_source_drift": drift,
        "beat_source_drift_allowed": allowed,
    }
