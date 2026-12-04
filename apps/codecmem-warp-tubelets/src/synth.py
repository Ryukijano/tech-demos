"""Synthetic scrolling-texture clips with a moving sprite.

The texture is grayscale white noise, so a one-pixel shift is not a periodic
alias, and it cannot be mistaken for the red or blue sprite. The sprite is
painted in frame coordinates after the crop, so its motion is not the
background flow. Positions stay on screen by bouncing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Never

import numpy as np

Kind = Literal["scroll_h", "scroll_v", "scroll_diag"]
MAIN_KINDS: tuple[Kind, ...] = ("scroll_h", "scroll_v", "scroll_diag")

RED = np.asarray([0.95, 0.05, 0.05], dtype=np.float32)
BLUE = np.asarray([0.05, 0.25, 0.95], dtype=np.float32)


@dataclass(frozen=True)
class Spec:
    name: str
    frames: int
    height: int
    width: int
    scroll: tuple[int, int]
    sprite_vel: tuple[float, float]
    sprite2_vel: tuple[float, float] | None = None
    sprite2_from: int | None = None
    cut_at: int | None = None
    noise: float = 0.0
    occlude: bool = False
    sprite_size: int = 5


def main_spec(kind: Kind, frames: int, height: int, width: int, sprite_size: int) -> Spec:
    if kind == "scroll_h":
        return Spec(kind, frames, height, width, (0, 1), (1, 0), sprite_size=sprite_size)
    if kind == "scroll_v":
        return Spec(kind, frames, height, width, (1, 0), (0, -1), sprite_size=sprite_size)
    if kind == "scroll_diag":
        # A second blue sprite shares this clip. The probe tracks only the red one.
        return Spec(
            kind,
            frames,
            height,
            width,
            (1, 1),
            (-1, 0),
            (0, -1),
            sprite_size=sprite_size,
        )
    _never(kind)


def _never(value: Never) -> None:
    raise AssertionError(f"unhandled kind {value}")


def _bounce(pos: float, vel: float, limit: int, size: int) -> tuple[float, float]:
    nxt = pos + vel
    upper = float(limit - size)
    if nxt < 0.0:
        nxt = -nxt
        vel = -vel
    if nxt > upper:
        nxt = upper - (nxt - upper)
        vel = -vel
    nxt = min(max(nxt, 0.0), upper)
    return nxt, vel


def _gray_noise(rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    column = rng.random((height, width, 1), dtype=np.float32)
    return np.repeat(column, 3, axis=2)


def _stamp(frame: np.ndarray, top: float, left: float, size: int, color: np.ndarray) -> None:
    y0 = int(np.floor(top))
    x0 = int(np.floor(left))
    height, width = frame.shape[:2]
    for dy in range(size):
        yy = y0 + dy
        if yy < 0 or yy >= height:
            continue
        for dx in range(size):
            xx = x0 + dx
            if 0 <= xx < width:
                frame[yy, xx] = color


def _centroid(top: float, left: float, size: int) -> tuple[float, float]:
    return top + 0.5 * (size - 1), left + 0.5 * (size - 1)


def render(spec: Spec, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    height, width, frames = spec.height, spec.width, spec.frames
    steps = max(frames - 1, 1)
    sy, sx = spec.scroll
    pad_y = abs(sy) * steps + 2
    pad_x = abs(sx) * steps + 2
    tex = _gray_noise(rng, height + pad_y, width + pad_x)
    tex_b = _gray_noise(rng, height + pad_y, width + pad_x)
    y = float(8 + int(rng.integers(0, max(height // 5, 1))))
    x = float(10 + int(rng.integers(0, max(width // 5, 1))))
    vy, vx = spec.sprite_vel
    y2 = float(height // 2 + int(rng.integers(0, max(height // 6, 1))))
    x2 = float(width // 2 + int(rng.integers(0, max(width // 6, 1))))
    if spec.sprite2_vel is None:
        vy2, vx2 = 0.0, 0.0
    else:
        vy2, vx2 = spec.sprite2_vel
    out = np.empty((frames, height, width, 3), dtype=np.float32)
    gt = np.empty((frames, 2), dtype=np.float32)
    size = spec.sprite_size
    for t in range(frames):
        use_b = spec.cut_at is not None and t >= spec.cut_at
        src = tex_b if use_b else tex
        y0 = abs(sy) * t
        x0 = abs(sx) * t
        frame = src[y0 : y0 + height, x0 : x0 + width].copy()
        if use_b and t == spec.cut_at:
            y = float(height // 3)
            x = float(width // 3)
        _stamp(frame, y, x, size, RED)
        cy, cx = _centroid(y, x, size)
        show2 = spec.sprite2_vel is not None and (spec.sprite2_from is None or t >= spec.sprite2_from)
        if show2:
            _stamp(frame, y2, x2, size, BLUE)
        if spec.occlude:
            frame[28:36, :, :] = np.asarray([0.55, 0.55, 0.55], dtype=np.float32)
        if spec.noise > 0.0:
            frame = np.clip(frame + rng.normal(0.0, spec.noise, frame.shape).astype(np.float32), 0.0, 1.0)
        out[t] = frame
        gt[t, 0] = cy
        gt[t, 1] = cx
        y, vy = _bounce(y, vy, height, size)
        x, vx = _bounce(x, vx, width, size)
        if spec.sprite2_vel is not None:
            y2, vy2 = _bounce(y2, vy2, height, size)
            x2, vx2 = _bounce(x2, vx2, width, size)
    return {"frames": out, "gt_xy": gt}
