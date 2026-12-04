"""Token stride only.

Upstream ``frozen_dit_tracks/backbones.py`` builds CogVideoX, Wan2.1 and
Cosmos-Predict2 and downloads their checkpoints from Hugging Face. That file
is not vendored. ``STRIDE`` is the constant those models use (16 model pixels
per spatial token), copied as a number so ``tracker.py`` can stay unmodified.
"""

from __future__ import annotations

STRIDE = 16


def build_backbone(*_args: object, **_kwargs: object) -> None:
    """Refuse to construct a video DiT or fetch weights."""
    raise RuntimeError(
        "DiT weights are not downloaded in this demo. "
        "A GPU run needs Gyanateet's approval."
    )
