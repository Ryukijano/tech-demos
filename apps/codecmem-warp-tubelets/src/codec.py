"""Clean-room tubelet codec.

Reading of Zhu et al., Section 4.1 and Supplement A (arXiv:2612.04174).
No file from an upstream repo is copied: the project page and the paper do
not link a CodecMem release. FastGen is not imported.

A window of n frames is predicted by warping the codec's own previous
reconstruction with one flow, reused at every step. Multi-scale tubelets are
then chosen greedily to cut squared error. A candidate whose current
prediction is already at or above `gamma_db` is skipped. Each tubelet is one
token, whatever its scale. After selection, the window is rebuilt frame by
frame: warp the running reconstruction with a fresh flow, then keep, in every
thumbnail block, whichever of the warp and the stored thumbnail is closer to
the original.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flow import repeat_warp, tile_flow, warp

THUMB = 8
SCALES = (8, 16, 32)


@dataclass(frozen=True)
class Tubelet:
    y: int
    x: int
    s: int
    t0: int
    thumb: np.ndarray  # (n, 8, 8, 3)


@dataclass
class Encode:
    recon: np.ndarray
    tubelets: list[Tubelet]
    tokens: int
    dense_tokens: int
    per_window: list[int]
    seconds: float
    psnr_db: float


def psnr(a: np.ndarray, b: np.ndarray, cap: float = 99.0) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return cap
    value = 10.0 * np.log10(1.0 / mse)
    if value > cap:
        return cap
    return float(value)


def _psnr_from_sse(sse: float, count: int, cap: float) -> float:
    mse = sse / max(count, 1)
    if mse <= 1e-12:
        return cap
    value = 10.0 * np.log10(1.0 / mse)
    return float(min(value, cap))


def downsample(box: np.ndarray, thumb: int = THUMB) -> np.ndarray:
    n, size, _, channels = box.shape
    if size == thumb:
        return np.ascontiguousarray(box, dtype=np.float32)
    factor = size // thumb
    shaped = box.reshape(n, thumb, factor, thumb, factor, channels)
    return shaped.mean(axis=(2, 4)).astype(np.float32)


def upsample(thumb: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize (n, 8, 8, 3) -> (n, size, size, 3)."""
    n, th, tw, channels = thumb.shape
    if th == size and tw == size:
        return np.ascontiguousarray(thumb, dtype=np.float32)
    ys = (np.arange(size, dtype=np.float32) + 0.5) * (th / size) - 0.5
    xs = (np.arange(size, dtype=np.float32) + 0.5) * (tw / size) - 0.5
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    wy = (ys - y0).astype(np.float32)
    wx = (xs - x0).astype(np.float32)
    y1 = y0 + 1
    x1 = x0 + 1
    y0 = np.clip(y0, 0, th - 1)
    x0 = np.clip(x0, 0, tw - 1)
    y1 = np.clip(y1, 0, th - 1)
    x1 = np.clip(x1, 0, tw - 1)
    out = np.empty((n, size, size, channels), dtype=np.float32)
    wy_b = wy[:, None]
    wx_b = wx[None, :]
    for i in range(n):
        ia = thumb[i, y0[:, None], x0[None, :], :]
        ib = thumb[i, y0[:, None], x1[None, :], :]
        ic = thumb[i, y1[:, None], x0[None, :], :]
        id_ = thumb[i, y1[:, None], x1[None, :], :]
        out[i] = (
            ia * (1.0 - wy_b)[..., None] * (1.0 - wx_b)[..., None]
            + ib * (1.0 - wy_b)[..., None] * wx_b[..., None]
            + ic * wy_b[..., None] * (1.0 - wx_b)[..., None]
            + id_ * wy_b[..., None] * wx_b[..., None]
        )
    return out


def _candidates(height: int, width: int, scales: tuple[int, ...]) -> list[tuple[int, int, int]]:
    found: list[tuple[int, int, int]] = []
    for scale in scales:
        for y in range(0, height - scale + 1, scale):
            for x in range(0, width - scale + 1, scale):
                found.append((y, x, scale))
    return found


def _overlaps(a: tuple[int, int, int], b: tuple[int, int, int]) -> bool:
    ay, ax, a_s = a
    by, bx, b_s = b
    return not (ax + a_s <= bx or bx + b_s <= ax or ay + a_s <= by or by + b_s <= ay)


def _paste_box(dst: np.ndarray, up: np.ndarray, gt_box: np.ndarray) -> np.ndarray:
    """Per thumbnail block, keep whichever of `dst` and `up` is closer to `gt_box`."""
    n, size, _, _ = up.shape
    factor = size // THUMB
    if factor == 1:
        err_u = np.sum((up - gt_box) ** 2, axis=-1)
        err_d = np.sum((dst - gt_box) ** 2, axis=-1)
        take = err_u < err_d
        return np.where(take[..., None], up, dst).astype(np.float32)
    pred = dst.reshape(n, THUMB, factor, THUMB, factor, 3)
    ur = up.reshape(n, THUMB, factor, THUMB, factor, 3)
    gr = gt_box.reshape(n, THUMB, factor, THUMB, factor, 3)
    sse_p = np.sum((pred - gr) ** 2, axis=(0, 2, 4, 5))
    sse_u = np.sum((ur - gr) ** 2, axis=(0, 2, 4, 5))
    take = sse_u < sse_p
    mixed = np.where(take[None, :, None, :, None, None], ur, pred)
    return mixed.reshape(n, size, size, 3).astype(np.float32)


def select_tubelets(
    gt: np.ndarray,
    pred: np.ndarray,
    k_max: int,
    gamma_db: float,
    scales: tuple[int, ...] = SCALES,
    psnr_cap: float = 99.0,
) -> tuple[list[int], np.ndarray, list[np.ndarray]]:
    """Greedy set of at most `k_max` candidates. Returns indices, canvas, thumbs."""
    if k_max < 0:
        raise ValueError("k_max must be >= 0")
    recon = np.array(pred, dtype=np.float32, copy=True)
    cands = _candidates(gt.shape[1], gt.shape[2], scales)
    thumbs: list[np.ndarray] = []
    ups: list[np.ndarray] = []
    sse_tube = np.empty(len(cands), dtype=np.float64)
    for i, (y, x, scale) in enumerate(cands):
        box = gt[:, y : y + scale, x : x + scale]
        thumb = downsample(box)
        up = upsample(thumb, scale)
        thumbs.append(thumb)
        ups.append(up)
        sse_tube[i] = float(np.sum((up - box) ** 2))

    scores = np.full(len(cands), -np.inf, dtype=np.float64)

    def rescore(i: int) -> float:
        y, x, scale = cands[i]
        box_r = recon[:, y : y + scale, x : x + scale]
        box_g = gt[:, y : y + scale, x : x + scale]
        sse = float(np.sum((box_r - box_g) ** 2))
        quality = _psnr_from_sse(sse, box_g.size, psnr_cap)
        if quality >= gamma_db:
            return -np.inf
        # Eq. 3: whole-box error minus the upsampled thumbnail. Block-wise paste
        # can only remove more, so this score is the paper's lower bound.
        return sse - sse_tube[i]

    for i in range(len(cands)):
        scores[i] = rescore(i)

    chosen: list[int] = []
    taken = np.zeros(len(cands), dtype=bool)
    while len(chosen) < k_max:
        i = int(np.argmax(scores))
        if not np.isfinite(scores[i]) or scores[i] <= 1e-6:
            break
        y, x, scale = cands[i]
        recon[:, y : y + scale, x : x + scale] = _paste_box(
            recon[:, y : y + scale, x : x + scale],
            ups[i],
            gt[:, y : y + scale, x : x + scale],
        )
        taken[i] = True
        chosen.append(i)
        scores[i] = -np.inf
        for j, other in enumerate(cands):
            if taken[j] or not _overlaps(cands[i], other):
                continue
            # Only boxes that share pixels with the paste can change.
            scores[j] = rescore(j)
    return chosen, recon, thumbs


def _closed_loop(
    ref: np.ndarray,
    gt: np.ndarray,
    chosen: list[int],
    cands: list[tuple[int, int, int]],
    thumbs: list[np.ndarray],
    tile: int,
    radius: int,
    mae_gain: float,
) -> np.ndarray:
    """Supplement A: per-frame flow from the running reconstruction, then paste."""
    n = gt.shape[0]
    out = np.empty_like(gt)
    current = ref
    for k in range(n):
        flow = tile_flow(current, gt[k], tile=tile, radius=radius, mae_gain=mae_gain)
        pred = warp(current, flow)
        for i in chosen:
            y, x, scale = cands[i]
            up = upsample(thumbs[i][k : k + 1], scale)
            pred[y : y + scale, x : x + scale] = _paste_box(
                pred[y : y + scale, x : x + scale][None],
                up,
                gt[k : k + 1, y : y + scale, x : x + scale],
            )[0]
        out[k] = pred
        current = pred
    return out


def _uniform_indices(n_cells: int, k: int) -> np.ndarray:
    if k <= 0:
        return np.zeros(0, dtype=np.int32)
    if k >= n_cells:
        return np.arange(n_cells, dtype=np.int32)
    return (np.arange(k, dtype=np.int32) * n_cells) // k


def encode_clip(
    frames: np.ndarray,
    *,
    mode: str,
    window: int,
    tile: int,
    radius: int,
    gamma_db: float,
    k_max: int,
    scales: tuple[int, ...] = SCALES,
    match_k: list[int] | None = None,
    use_gate: bool = True,
    psnr_cap: float = 99.0,
    mae_gain: float = 0.1 / 255.0,
) -> tuple[np.ndarray, list[Tubelet], list[int]]:
    """Encode one clip.

    `mode` is codec, nowarp, uniform, or dense.
    `match_k[w]` overrides the per-window budget (equal-budget baselines).
    """
    if mode not in ("codec", "nowarp", "uniform", "dense"):
        raise ValueError(f"unknown mode {mode}")
    total, height, width, _ = frames.shape
    recon = np.empty_like(frames)
    recon[0] = frames[0]
    tubelets: list[Tubelet] = []
    per_window: list[int] = []
    if mode == "dense":
        recon[:] = frames
        return recon, tubelets, per_window

    ref = frames[0].astype(np.float32, copy=True)
    t = 1
    w = 0
    cands = _candidates(height, width, scales)
    fine = [(y, x, tile) for y, x, scale in cands if scale == tile]
    while t < total:
        n = min(window, total - t)
        gt = frames[t : t + n]
        budget = k_max if match_k is None else int(match_k[w])
        gate = gamma_db if use_gate else 1.0e9
        if mode == "uniform":
            pred = np.broadcast_to(ref, gt.shape).copy()
            idx = _uniform_indices(len(fine), budget)
            chosen_local = idx.tolist()
            thumbs = [downsample(gt[:, y : y + tile, x : x + tile]) for y, x, _ in (fine[i] for i in chosen_local)]
            canvas = pred
            for thumb, i in zip(thumbs, chosen_local):
                y, x, scale = fine[i]
                up = upsample(thumb, scale)
                canvas[:, y : y + scale, x : x + scale] = _paste_box(
                    canvas[:, y : y + scale, x : x + scale],
                    up,
                    gt[:, y : y + scale, x : x + scale],
                )
            # Hold the pasted reference through the window (no flow).
            recon[t : t + n] = canvas
            for thumb, i in zip(thumbs, chosen_local):
                y, x, scale = fine[i]
                tubelets.append(Tubelet(y, x, scale, t, thumb))
            per_window.append(len(chosen_local))
            ref = canvas[-1]
        else:
            if mode == "codec":
                flow = tile_flow(ref, gt[0], tile=tile, radius=radius, mae_gain=mae_gain)
                pred = repeat_warp(ref, flow, n)
            elif mode == "nowarp":
                pred = np.broadcast_to(ref, gt.shape).copy()
            else:
                raise ValueError(mode)
            chosen, _canvas, thumbs = select_tubelets(
                gt, pred, budget, gate, scales=scales, psnr_cap=psnr_cap
            )
            if mode == "codec":
                built = _closed_loop(ref, gt, chosen, cands, thumbs, tile, radius, mae_gain)
            else:
                built = np.broadcast_to(ref, gt.shape).copy()
                for i in chosen:
                    y, x, scale = cands[i]
                    up = upsample(thumbs[i], scale)
                    built[:, y : y + scale, x : x + scale] = _paste_box(
                        built[:, y : y + scale, x : x + scale],
                        up,
                        gt[:, y : y + scale, x : x + scale],
                    )
            recon[t : t + n] = built
            for i in chosen:
                y, x, scale = cands[i]
                tubelets.append(Tubelet(y, x, scale, t, thumbs[i]))
            per_window.append(len(chosen))
            ref = built[-1]
        t += n
        w += 1
    return recon, tubelets, per_window


def sprite_centroid(
    tubelets: list[Tubelet],
    frame_index: int,
    color: np.ndarray,
    tol: float,
    min_pixels: int,
) -> tuple[float, float] | None:
    """Centroid of sprite-colored pixels in stored thumbnails. No flow is read."""
    ys: list[np.ndarray] = []
    xs: list[np.ndarray] = []
    target = np.asarray(color, dtype=np.float32)
    for tube in tubelets:
        local = frame_index - tube.t0
        if local < 0 or local >= tube.thumb.shape[0]:
            continue
        up = upsample(tube.thumb[local : local + 1], tube.s)[0]
        mask = np.max(np.abs(up - target), axis=-1) < tol
        if not np.any(mask):
            continue
        yy, xx = np.nonzero(mask)
        ys.append(yy.astype(np.float32) + tube.y)
        xs.append(xx.astype(np.float32) + tube.x)
    if not ys:
        return None
    y = np.concatenate(ys)
    x = np.concatenate(xs)
    if int(y.size) < min_pixels:
        return None
    return float(y.mean()), float(x.mean())


def dense_patches(frame: np.ndarray, frame_index: int, tile: int) -> list[Tubelet]:
    height, width = frame.shape[:2]
    found: list[Tubelet] = []
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            patch = frame[y : y + tile, x : x + tile][None]
            found.append(Tubelet(y, x, tile, frame_index, np.ascontiguousarray(patch, dtype=np.float32)))
    return found


def dense_token_count(frames: np.ndarray, tile: int) -> int:
    total, height, width, _ = frames.shape
    return int(total * (height // tile) * (width // tile))


def codec_token_count(frames: np.ndarray, tubelets: list[Tubelet], tile: int) -> int:
    """Sink frame as dense patches, plus one token per tubelet."""
    height, width = frames.shape[1:3]
    sink = (height // tile) * (width // tile)
    return int(sink + len(tubelets))
