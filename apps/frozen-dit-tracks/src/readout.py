"""Run the vendored tracker on one synthetic clip."""

from __future__ import annotations

from typing import Any

import numpy as np

from frozen_dit_tracks import Settings, track

from metrics import percent, score_video
from standin import AppearanceStandIn


def track_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Worker entry. ``spec`` holds one clip plus readout settings. CPU only."""
    model = AppearanceStandIn(
        seed=int(spec["seed"]),
        color_scale=float(spec["color_scale"]),
        pool_sigma=float(spec["pool_sigma"]),
        noise_std=float(spec["noise_std"]),
        head1_scale=float(spec["head1_scale"]),
    )
    threshold = spec["threshold"]
    if isinstance(threshold, list):
        threshold = tuple(float(item) for item in threshold)
    settings = Settings(
        model="standin",
        model_hw=(int(spec["height"]), int(spec["width"])),
        block=0,
        t=0,
        beta=float(spec["beta"]),
        visibility=str(spec["visibility"]),
        threshold=threshold,
        window=int(spec["window"]),
    )
    out = track(model, spec["video"], spec["queries"], settings)
    return {
        "tracks": np.asarray(out.tracks, dtype=np.float32),
        "visible": np.asarray(out.visible, dtype=bool),
        "scores": np.asarray(out.scores, dtype=np.float32),
        "cycle_err": np.asarray(out.cycle_err, dtype=np.float32),
        "forwards": int(out.forwards),
        "seconds": float(out.seconds),
    }


def score_tracks(clip: dict[str, Any], tracks: np.ndarray, visible: np.ndarray) -> dict[str, float]:
    """TAP-Vid first metrics on a 0–100 scale."""
    raw = score_video(clip["query_t"], clip["occluded"], clip["tracks"], visible, tracks)
    return percent(raw)


def force_query_visible(clip: dict[str, Any], visible: np.ndarray) -> np.ndarray:
    """The tracker forces the query frame visible. Keep that when a mask is reused."""
    out = np.array(visible, copy=True, dtype=bool)
    rows = np.arange(out.shape[0])
    out[rows, clip["query_t"]] = True
    return out
