"""Synthetic clips with known point tracks.

Colored disks move on a dark field. Ground truth is the disk centre. Occluded
frames are not painted, so a colour feature cannot see the point. Default
paths come from a NumPy generator seeded by the full seed and the motion
kind, so seed 0 is not seed 100.
"""

from __future__ import annotations

import hashlib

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
COLORS = _COLORS
_KIND_SALT = {"translate": 11, "bounce": 29, "occlude": 47}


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


def _off_centre(coord: np.ndarray) -> np.ndarray:
    """Push a coordinate that sits on a token centre 3 px away from it."""
    nearest = np.round((coord - 8.0) / 16.0) * 16.0 + 8.0
    delta = coord - nearest
    shifted = coord.copy()
    close = np.abs(delta) < 2.0
    shifted[close] = nearest[close] + np.where(delta[close] >= 0.0, 3.0, -3.0)
    return np.clip(shifted, 20.0, 236.0)


def _separate(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Redraw a start that lands on another disk. Still a function of ``rng``."""
    for i in range(1, x.shape[0]):
        for _ in range(12):
            crowded = False
            for j in range(i):
                if (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 < 28.0 ** 2:
                    crowded = True
                    break
            if not crowded:
                break
            x[i] = float(_off_centre(rng.uniform(28.0, 220.0, size=1))[0])
            y[i] = float(_off_centre(rng.uniform(28.0, 220.0, size=1))[0])
    return x, y


def _generator(mixed: int) -> np.random.Generator:
    """PCG64, pinned. A negative mix is folded into range so the constructor accepts it.

    Positive mixes are passed through unchanged. That is the stream the scored
    clips were drawn from, which matches ``default_rng`` on this NumPy.
    """
    if mixed < 0:
        mixed %= 2**63
    return np.random.Generator(np.random.PCG64(mixed))


def _drawn_state(
    seed: int, kind: str, n_points: int, speed_scale: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = _generator(int(seed) * 1_000_003 + _KIND_SALT[kind])
    x = _off_centre(rng.uniform(28.0, 220.0, size=n_points))
    y = _off_centre(rng.uniform(28.0, 220.0, size=n_points))
    x, y = _separate(x, y, rng)
    speed = rng.uniform(3.6, 6.2, size=n_points) * float(speed_scale)
    direction = rng.choice(np.asarray([-1.0, 1.0]), size=n_points)
    vx = direction * speed
    if kind == "bounce":
        vy = rng.uniform(1.0, 2.2, size=n_points) * rng.choice(np.asarray([-1.0, 1.0]), size=n_points)
        vy = vy * float(speed_scale)
    elif kind in ("translate", "occlude"):
        vy = np.zeros(n_points, dtype=np.float64)
    else:
        raise ValueError(kind)
    return x, y, vx, vy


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
    drawn_x, drawn_y, drawn_vx, drawn_vy = _drawn_state(seed, kind, n_points, speed_scale)
    if starts is None:
        x = drawn_x
        y = drawn_y
    else:
        x = np.asarray(starts, dtype=np.float64)[:, 0].copy()
        y = np.asarray(starts, dtype=np.float64)[:, 1].copy()
        if x.shape[0] != n_points:
            raise ValueError("starts length does not match n_points")
    if velocity is None:
        vx = drawn_vx
        vy = drawn_vy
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
        rng = _generator(int(seed) + 9973)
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


def clip_fingerprint(clip: dict[str, object]) -> str:
    """Hash of the labelled pixels and tracks. Selection and eval must not share one."""
    parts = [
        np.ascontiguousarray(clip["tracks"]).tobytes(),
        np.ascontiguousarray(clip["occluded"]).tobytes(),
        np.ascontiguousarray(clip["queries"]).tobytes(),
        np.ascontiguousarray(clip["video"]).tobytes(),
    ]
    return hashlib.sha256(b"".join(parts)).hexdigest()
