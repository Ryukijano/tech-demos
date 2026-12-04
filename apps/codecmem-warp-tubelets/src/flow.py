"""Tile optical flow for the CodecMem toy.

This is not DIS (Kroeger et al., ECCV 2016). The paper estimates flow with DIS
on grayscale frames at half resolution, one vector per 8x8 tile, and zeros a
tile when warping beats a copy by less than 0.1 on the 0-255 scale. Here each
8x8 tile gets one integer vector from a full-resolution sum-of-squared-errors
search. The warp is backward: W(X, f)(p) = X(p + f(p)).
"""

from __future__ import annotations

import numpy as np

MAE_GAIN = 0.1 / 255.0


def gray(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float32, copy=False)
    return 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]


def tile_flow(
    ref: np.ndarray,
    tgt: np.ndarray,
    tile: int = 8,
    radius: int = 8,
    mae_gain: float = MAE_GAIN,
) -> np.ndarray:
    """Flow from `tgt` back to `ref`, constant on each `tile` square.

    The returned array has shape (H, W, 2) and stores (dx, dy) in pixels.
    Sampling `ref` at p + flow(p) reconstructs `tgt`.
    """
    if ref.shape != tgt.shape or ref.ndim != 3:
        raise ValueError("ref and tgt must be HxWx3 and the same shape")
    height, width = ref.shape[:2]
    if height % tile or width % tile:
        raise ValueError("frame size must be a multiple of the tile")
    ref_g = gray(ref)
    tgt_g = gray(tgt)
    padded = np.pad(ref_g, radius, mode="edge")
    shifts: list[np.ndarray] = []
    disp: list[tuple[int, int]] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            y0 = radius + dy
            x0 = radius + dx
            shifts.append(padded[y0 : y0 + height, x0 : x0 + width])
            disp.append((dx, dy))
    stack = np.stack(shifts, axis=0)
    err = (stack - tgt_g[None]) ** 2
    n_y = height // tile
    n_x = width // tile
    tiled = err.reshape(err.shape[0], n_y, tile, n_x, tile).mean(axis=(2, 4))
    best = np.argmin(tiled, axis=0)
    dx_lut = np.asarray([d[0] for d in disp], dtype=np.float32)
    dy_lut = np.asarray([d[1] for d in disp], dtype=np.float32)
    dx = np.repeat(np.repeat(dx_lut[best], tile, axis=0), tile, axis=1)
    dy = np.repeat(np.repeat(dy_lut[best], tile, axis=0), tile, axis=1)
    flow = np.stack([dx, dy], axis=-1)
    return suppress_weak(ref, tgt, flow, tile, mae_gain=mae_gain)


def suppress_weak(
    ref: np.ndarray,
    tgt: np.ndarray,
    flow: np.ndarray,
    tile: int,
    mae_gain: float = MAE_GAIN,
) -> np.ndarray:
    """Zero tiles whose warp does not beat a copy by `mae_gain` (0-1 scale)."""
    warped = warp(ref, flow)
    gain = _tile_mae(ref, tgt, tile) - _tile_mae(warped, tgt, tile)
    keep = gain >= mae_gain
    mask = np.repeat(np.repeat(keep, tile, axis=0), tile, axis=1)
    out = flow.copy()
    out[~mask] = 0.0
    return out


def _tile_mae(a: np.ndarray, b: np.ndarray, tile: int) -> np.ndarray:
    diff = np.mean(np.abs(a - b), axis=-1)
    n_y = diff.shape[0] // tile
    n_x = diff.shape[1] // tile
    return diff.reshape(n_y, tile, n_x, tile).mean(axis=(1, 3))


def warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Backward bilinear warp. Out-of-bounds samples use the edge pixel."""
    height, width = image.shape[:2]
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float32),
        np.arange(width, dtype=np.float32),
        indexing="ij",
    )
    x = xx + flow[..., 0]
    y = yy + flow[..., 1]
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = (x - x0).astype(np.float32)
    wy = (y - y0).astype(np.float32)
    x0c = np.clip(x0, 0, width - 1)
    x1c = np.clip(x1, 0, width - 1)
    y0c = np.clip(y0, 0, height - 1)
    y1c = np.clip(y1, 0, height - 1)
    ia = image[y0c, x0c]
    ib = image[y0c, x1c]
    ic = image[y1c, x0c]
    id_ = image[y1c, x1c]
    w00 = (1.0 - wy)[..., None] * (1.0 - wx)[..., None]
    w01 = (1.0 - wy)[..., None] * wx[..., None]
    w10 = wy[..., None] * (1.0 - wx)[..., None]
    w11 = wy[..., None] * wx[..., None]
    return (w00 * ia + w01 * ib + w10 * ic + w11 * id_).astype(np.float32)


def repeat_warp(image: np.ndarray, flow: np.ndarray, steps: int) -> np.ndarray:
    """Apply the same flow `steps` times. Index 0 is one warp of `image`."""
    frames = np.empty((steps,) + image.shape, dtype=np.float32)
    current = image
    for k in range(steps):
        current = warp(current, flow)
        frames[k] = current
    return frames
