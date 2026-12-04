"""Unit checks for the clean-room codec. Not the pre-registered seeds."""

from __future__ import annotations

import numpy as np

import codec
import flow
import synth


def test_integer_shift_flow() -> None:
    rng = np.random.default_rng(7)
    ref = rng.random((64, 64, 3), dtype=np.float32)
    shift = 3
    tgt = np.zeros_like(ref)
    tgt[:, : 64 - shift] = ref[:, shift:]
    tgt[:, 64 - shift :] = rng.random((64, shift, 3), dtype=np.float32)
    estimated = flow.tile_flow(ref, tgt, tile=8, radius=8)
    center = estimated[24:40, 24:40]
    if not np.all(center[..., 0] == shift) or not np.all(center[..., 1] == 0):
        raise AssertionError(f"expected dx={shift} on the interior, got {center[0, 0]}")
    warped = flow.warp(ref, estimated)
    err = np.mean(np.abs(warped[8:56, 8:56] - tgt[8:56, 8:56]))
    if err > 1e-5:
        raise AssertionError(f"warp error {err}")


def test_weak_flow_is_zero() -> None:
    rng = np.random.default_rng(1)
    image = rng.random((32, 32, 3), dtype=np.float32)
    estimated = flow.tile_flow(image, image, tile=8, radius=4)
    if np.any(estimated != 0):
        raise AssertionError("identical frames should not keep a flow")


def test_upsample_clamps_both_neighbors() -> None:
    thumb = np.zeros((1, 8, 8, 3), dtype=np.float32)
    thumb[0, 0, 0] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    up = codec.upsample(thumb, 16)
    corner = up[0, 0, 0]
    if not np.allclose(corner, [1.0, 0.0, 0.0]):
        raise AssertionError(f"border sample {corner} blended in the neighbor")


def test_scale8_roundtrip() -> None:
    rng = np.random.default_rng(2)
    box = rng.random((2, 8, 8, 3), dtype=np.float32)
    back = codec.upsample(codec.downsample(box), 8)
    if not np.allclose(back, box):
        raise AssertionError("8x8 thumbnail is not exact")


def test_static_clip_stores_nothing() -> None:
    frame = np.random.default_rng(3).random((32, 32, 3), dtype=np.float32)
    frames = np.stack([frame for _ in range(9)], axis=0)
    recon, tubes, per = codec.encode_clip(
        frames,
        mode="codec",
        window=4,
        tile=8,
        radius=4,
        gamma_db=28.0,
        k_max=8,
        scales=(8, 16),
    )
    if tubes or any(per):
        raise AssertionError(f"static clip stored {len(tubes)} tubelets")
    if codec.psnr(recon, frames) < 50.0:
        raise AssertionError("static reconstruction is not exact")


def test_scroll_keeps_psnr_and_sprite() -> None:
    spec = synth.main_spec("scroll_h", frames=17, height=64, width=64, sprite_size=5)
    clip = synth.render(spec, seed=99)
    frames = clip["frames"]
    recon, tubes, per = codec.encode_clip(
        frames,
        mode="codec",
        window=4,
        tile=8,
        radius=8,
        gamma_db=28.0,
        k_max=32,
    )
    score = codec.psnr(recon[1:], frames[1:])
    if score < 28.0:
        raise AssertionError(f"design clip PSNR {score:.2f} dB")
    tokens = codec.codec_token_count(frames, tubes, 8)
    dense = codec.dense_token_count(frames, 8)
    if tokens > 0.20 * dense:
        raise AssertionError(f"token ratio {tokens / dense:.3f}")
    color = synth.RED
    misses = 0
    for t in range(9, 17):
        hit = codec.sprite_centroid(tubes, t, color, 0.35, 3)
        if hit is None:
            misses += 1
            continue
        err = float(np.hypot(hit[0] - clip["gt_xy"][t, 0], hit[1] - clip["gt_xy"][t, 1]))
        if err > 4.0:
            raise AssertionError(f"frame {t} probe error {err:.2f}px")
    if misses:
        raise AssertionError(f"sprite missing from memory on {misses} frames")
    # Flow is not a stored token: an empty memory cannot see the sprite.
    if codec.sprite_centroid([], 8, color, 0.35, 3) is not None:
        raise AssertionError("empty memory returned a centroid")


def test_uniform_count() -> None:
    idx = codec._uniform_indices(64, 5)
    if len(idx) != 5 or len(set(idx.tolist())) != 5:
        raise AssertionError(f"uniform indices {idx}")


def main() -> None:
    test_integer_shift_flow()
    test_weak_flow_is_zero()
    test_upsample_clamps_both_neighbors()
    test_scale8_roundtrip()
    test_static_clip_stores_nothing()
    test_scroll_keeps_psnr_and_sprite()
    test_uniform_count()
    print("tests ok")


if __name__ == "__main__":
    main()
