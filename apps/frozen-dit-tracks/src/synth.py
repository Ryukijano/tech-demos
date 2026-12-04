"""Synthetic clips with known point tracks.

Colored disks move on a dark field. Ground truth is the disk centre. Occluded
frames are not painted, so a colour feature cannot see the point. Paths are a
function of the seed and the kind. They do not use hash randomization.
"""

from __future__ import annotations

import numpy as np

HEIGHT = 256
WIDTH = 256
FRAMES = 16
N_POINTS = 6
PAINT_RADIUS = 7.0

KINDS = ("translate", "bounce", "occlude")

_COLORS = np.asarray(
    [
        [210, 40, 40],
        [40, 180, 70],
        [40, 90, 220],
        [220, 170, 30],
        [170, 50, 200],
        [30, 180, 190],
    ],
    dtype=np.float32,
)
_X0 = np.asarray([36, 84, 132, 52, 100, 164], dtype=np.float64)
_Y0 = np.asarray([28, 68, 108, 148, 188, 228], dtype=np.float64)
_SPEED = np.asarray([4.5, 5.2, 3.8, 6.1, 4.4, 5.6], dtype=np.float64)
_BOUNCE_VY = np.asarray([1.3, -1.1, 1.6, -1.4, 1.2, -1.5], dtype=np.float64)
COLORS = _COLORS


def _reflect(pos: np.ndarray, vel: np.ndarray, lo: float, hi: float) -> None:
    """In-place reflect so a step that crosses [lo, hi] comes back inside."""
    for _ in range(4):
        low = pos < lo
        high = pos > hi
        if not np.any(low | high):
            return
        vel[low] *= -1.0
        vel[high] *= -1.0
        pos[low] = lo + (lo - pos[low])
        pos[high] = hi - (pos[high] - hi)
    np.clip(pos, lo, hi, out=pos)


def paths(
    seed: int,
    kind: str,
    frames: int,
    n_points: int,
    speed_scale: float,
    starts: np.ndarray | None,
    velocity: np.ndarray | None,
) -> np.ndarray:
    """Return (N, T, 2) centres as (x, y) in pixels."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    if n_points < 1 or n_points > 6:
        raise ValueError("n_points must be from 1 to 6")
    if starts is None:
        # A small seed phase so seeds 0/1/2 are not the same path with a flipped sign.
        phase_x = float((seed * 3) % 5 - 2)
        phase_y = float((seed * 5) % 5 - 2)
        x = _X0[:n_points] + phase_x
        y = _Y0[:n_points] + phase_y
    else:
        x = np.asarray(starts, dtype=np.float64)[:, 0].copy()
        y = np.asarray(starts, dtype=np.float64)[:, 1].copy()
        if x.shape[0] != n_points:
            raise ValueError("starts length does not match n_points")
    sign = -1.0 if seed % 2 else 1.0
    if velocity is None:
        vx = sign * _SPEED[:n_points] * speed_scale
        if kind == "bounce":
            vy = sign * _BOUNCE_VY[:n_points] * speed_scale
        elif kind in ("translate", "occlude"):
            vy = np.zeros(n_points, dtype=np.float64)
        else:
            raise ValueError(kind)
    else:
        vel = np.asarray(velocity, dtype=np.float64)
        if vel.shape != (n_points, 2):
            raise ValueError("velocity shape must be (n_points, 2)")
        vx = vel[:, 0].copy()
        vy = vel[:, 1].copy()
    pos = np.zeros((n_points, frames, 2), dtype=np.float32)
    for frame in range(frames):
        pos[:, frame, 0] = x
        pos[:, frame, 1] = y
        x = x + vx
        y = y + vy
        _reflect(x, vx, 16.0, 240.0)
        _reflect(y, vy, 16.0, 240.0)
    return pos


def paint(
    pos: np.ndarray,
    occluded: np.ndarray,
    radius: float,
    colors: np.ndarray,
    noise: float,
    seed: int,
) -> np.ndarray:
    """Rasterise disks. pos is (N, T, 2) xy. Returns uint8 (T, H, W, 3)."""
    n_points, frames, _ = pos.shape
    video = np.empty((frames, HEIGHT, WIDTH, 3), dtype=np.float32)
    yy = np.arange(HEIGHT, dtype=np.float32)[:, None]
    xx = np.arange(WIDTH, dtype=np.float32)[None, :]
    inv = 1.0 / (2.0 * radius * radius) if radius > 0 else 0.0
    for frame in range(frames):
        canvas = np.full((HEIGHT, WIDTH, 3), 16.0, dtype=np.float32)
        for i in range(n_points):
            if occluded[i, frame] or radius <= 0:
                continue
            d2 = (xx - pos[i, frame, 0]) ** 2 + (yy - pos[i, frame, 1]) ** 2
            canvas += np.exp(-d2 * inv)[..., None] * colors[i]
        video[frame] = canvas
    if noise > 0:
        rng = np.random.default_rng(seed + 9973)
        video += rng.normal(0.0, noise, size=video.shape).astype(np.float32)
    return np.clip(video, 0, 255).astype(np.uint8)


def make_clip(
    seed: int,
    kind: str,
    *,
    frames: int = FRAMES,
    n_points: int = N_POINTS,
    radius: float = PAINT_RADIUS,
    noise: float = 0.0,
    duplicate_color: bool = False,
    speed_scale: float = 1.0,
    occlude_span: tuple[int, int] | None = None,
    pool_sigma: float = 8.0,
    starts: np.ndarray | None = None,
    velocity: np.ndarray | None = None,
) -> dict[str, object]:
    """One labelled clip. Queries are the first visible frame, TAP-Vid order (t, y, x)."""
    pos = paths(seed, kind, frames, n_points, speed_scale, starts, velocity)
    occluded = np.zeros((n_points, frames), dtype=bool)
    span = occlude_span
    if span is None and kind == "occlude":
        span = (6, 11)
    if span is not None:
        start, stop = span
        occluded[:, start:stop] = True
        if np.any(np.all(occluded, axis=1)):
            raise ValueError("a point is occluded for the whole clip")
    colors = _COLORS[:n_points].copy()
    if duplicate_color:
        colors[:] = colors[:1]
    video = paint(pos, occluded, radius, colors, noise, seed)
    query_t = np.argmax(~occluded, axis=1).astype(np.int32)
    queries = np.zeros((n_points, 3), dtype=np.float32)
    for i in range(n_points):
        t0 = int(query_t[i])
        queries[i, 0] = t0
        queries[i, 1] = pos[i, t0, 1]
        queries[i, 2] = pos[i, t0, 0]
    return {
        "name": f"s{seed}_{kind}",
        "seed": int(seed),
        "kind": kind,
        "video": video,
        "queries": queries,
        "tracks": pos,
        "occluded": occluded,
        "query_t": query_t,
        "pool_sigma": float(pool_sigma),
        "radius": float(radius),
    }
