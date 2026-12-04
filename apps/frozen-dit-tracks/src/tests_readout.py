"""Unit checks for the vendored readout and the stand-in. Not seeds 0/1/2."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import yaml

from frozen_dit_tracks.backbones import STRIDE, build_backbone
from frozen_dit_tracks.tracker import Settings, _localize, anchor_chunks, head_weights, per_head_maps, track
from frozen_dit_tracks.visibility import median3, search_grid, visible_mask

from metrics import score_video, snap_token_centres
from readout import score_tracks, track_spec
from run_experiment import _eval_clips, _selection_clips
from standin import COLOR_SCALE, HEAD1_SCALE, NOISE_STD, POOL_SIGMA
from synth import clip_fingerprint, make_clip

APP = Path(__file__).resolve().parents[1]
VENDOR = APP / "vendor" / "frozen_dit_tracks"
TRACKER_SHA = "983bf235930f1cf3031d80f5126745a665a6199049e79d84f0ff8e9d7fb8a13c"
VISIBILITY_SHA = "96175d359ab5cbb1f8e6cc175ea0bf1d752d83655cf20e4f2203dcbd1ac51ded"


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def _spec(clip: dict, **overrides: object) -> dict:
    spec = {
        "seed": clip["seed"],
        "video": clip["video"],
        "queries": clip["queries"],
        "height": 256,
        "width": 256,
        "beta": 2.0,
        "window": 5,
        "visibility": "always",
        "threshold": 0.0,
        "pool_sigma": clip["pool_sigma"],
        "color_scale": COLOR_SCALE,
        "noise_std": NOISE_STD,
        "head1_scale": HEAD1_SCALE,
    }
    spec.update(overrides)
    return spec


def test_vendor_bytes() -> None:
    tracker = hashlib.sha256((VENDOR / "tracker.py").read_bytes()).hexdigest()
    visibility = hashlib.sha256((VENDOR / "visibility.py").read_bytes()).hexdigest()
    _check(tracker == TRACKER_SHA, tracker)
    _check(visibility == VISIBILITY_SHA, visibility)
    _check(STRIDE == 16, str(STRIDE))
    try:
        build_backbone("cogvideox_2b")
    except RuntimeError as exc:
        _check("not downloaded" in str(exc), str(exc))
    else:
        raise AssertionError("build_backbone should refuse")


def test_anchor_chunks() -> None:
    for n_frames in (24, 50, 81, 250):
        for frac in (0.0, 0.37, 1.0):
            anchor = round(frac * (n_frames - 1))
            chunks = anchor_chunks(n_frames, anchor)
            _check(all(chunk[0] == anchor and len(chunk) <= 13 for chunk in chunks), "chunk shape")
            covered = {frame for chunk in chunks for frame in chunk[1:]}
            _check(covered == set(range(n_frames)) - {anchor}, f"coverage {n_frames} {anchor}")
    _check(len(anchor_chunks(50, 0)) == 5, "50 frames should be five passes")


def test_localize_and_heads() -> None:
    height, width = 6, 8
    ys, xs = np.mgrid[0:height, 0:width]
    centre = np.array([3.3, 2.6])
    row = np.exp(-((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2) / 0.5)
    xy, peak = _localize(torch.tensor(row, dtype=torch.float32).reshape(1, -1), height, width, window=5)
    _check(np.allclose(xy[0].numpy(), centre, atol=0.05), f"localize {xy}")
    _check(abs(float(peak) - float(row.max())) < 1e-5, "peak")
    maps = torch.rand(4, 10, 10)
    _check(torch.allclose(head_weights(maps, 0.0), torch.full((4, 10), 0.25)), "beta 0")
    weights = head_weights(maps, 2.0)
    _check(torch.allclose(weights.sum(0), torch.ones(10)), "weights sum")
    queries = torch.randn(3, 2, 12, 8)
    keys = torch.randn(3, 2, 12, 8)
    paired = per_head_maps(queries, keys, 1)
    _check(paired.shape == (3, 12, 12), str(tuple(paired.shape)))
    _check(torch.allclose(paired.sum((1, 2)), torch.full((3,), 12.0), atol=1e-4), "mass")


def test_visibility_rules() -> None:
    scores = np.array([[0.9, 0.05, 0.9, 0.9]])
    cycle = np.array([[0.0, 5.0, 0.2, 0.1]])
    _check(visible_mask(scores, cycle, "combo", (0.1, 1.0)).tolist() == [[True, True, True, True]], "combo")
    _check(visible_mask(scores, cycle, "raw", 0.1).tolist() == [[True, False, True, True]], "raw")
    _check(visible_mask(scores, cycle, "cycle", 1.0).tolist() == [[True, False, True, True]], "cycle")
    _check(median3(scores).tolist() == [[0.9, 0.9, 0.9, 0.9]], "median")
    _check(len(search_grid("combo")) == 18 * 15, "grid")


def test_metrics() -> None:
    rng = np.random.default_rng(0)
    frames, points = 8, 5
    target = rng.uniform(0, 256, (points, frames, 2)).astype(np.float32)
    occluded = np.zeros((points, frames), dtype=bool)
    occluded[0, 5:] = True
    query_t = np.zeros(points, dtype=np.int32)
    perfect = score_video(query_t, occluded, target, ~occluded, target)
    _check(abs(perfect["aj"] - 1.0) < 1e-8, str(perfect))
    _check(abs(perfect["delta"] - 1.0) < 1e-8, str(perfect))
    _check(abs(perfect["oa"] - 1.0) < 1e-8, str(perfect))
    shifted = target.copy()
    shifted[:, 1:, 0] += 3.0
    partial = score_video(query_t, np.zeros_like(occluded), target, np.ones_like(occluded), shifted)
    _check(abs(partial["delta"] - 0.6) < 1e-8, str(partial["delta"]))
    poisoned = target.copy()
    poisoned[:, 0, :] += 80.0
    ignored = score_video(query_t, occluded, target, ~occluded, poisoned)
    _check(abs(ignored["delta"] - 1.0) < 1e-8, "query frame must not count")
    snapped = snap_token_centres(np.asarray([[[16.0, 40.0]]], dtype=np.float32))
    _check(float(snapped[0, 0, 0]) == 24.0, str(snapped))


class _ToyBackbone:
    """Upstream CPU stand-in: features are the token's own coordinates."""

    device = torch.device("cpu")
    heads = 2

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return frames[:, :1, ::8, ::8]

    def forward_capture(self, latents: torch.Tensor, _t: int) -> tuple[torch.Tensor, torch.Tensor]:
        n_frames, _channels, h8, w8 = latents.shape
        height, width = h8 // 2, w8 // 2
        ys, xs = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
        code = torch.stack((xs.flatten(), ys.flatten()), dim=-1).float()
        feats = torch.cat((code, -0.5 * (code ** 2).sum(-1, keepdim=True)), dim=-1)
        query = torch.cat((code * 4, torch.ones(height * width, 1) * 4), dim=-1)
        queries = query.repeat(n_frames, 1)[None].repeat(self.heads, 1, 1)
        keys = feats.repeat(n_frames, 1)[None].repeat(self.heads, 1, 1)
        return queries, keys


def test_upstream_toy_backbone() -> None:
    video = np.zeros((20, 64, 96, 3), np.uint8)
    queries = np.array([[0, 24.0, 40.0], [7, 40.0, 16.0]], np.float32)
    settings = Settings("toy", (64, 96), block=0, t=0, beta=2.0, visibility="combo", threshold=(0.0, 1.0))
    out = track(_ToyBackbone(), video, queries, settings)
    _check(out.tracks.shape == (2, 20, 2), str(out.tracks.shape))
    _check(np.allclose(out.tracks[0, 0], [40.0, 24.0]), "query 0")
    _check(np.allclose(out.tracks[1, 7], [16.0, 40.0]), "query 1")
    _check(bool(out.visible[0, 0] and out.visible[1, 7]), "visible")
    _check(float(np.abs(out.tracks[0] - out.tracks[0, :1]).max()) < 8.0, "static drift")


def test_offcentre_local_mean_beats_argmax() -> None:
    """A point 4 px off a token centre. Argmax snaps to the centre; the 5x5 mean should not.

    x=20 is 4 px from the centre at 24 and 12 px from the centre at 8. y=136 is a centre,
    away from the border so the pool is not folded by padding.
    """
    clip = make_clip(
        99,
        "translate",
        frames=2,
        n_points=1,
        starts=np.asarray([[20.0, 136.0]]),
        velocity=np.zeros((1, 2)),
        speed_scale=0.0,
    )
    local = track_spec(_spec(clip, window=5))
    argmax = track_spec(_spec(clip, window=1))
    err_local = abs(float(local["tracks"][0, 1, 0]) - 20.0)
    err_argmax = abs(float(argmax["tracks"][0, 1, 0]) - 20.0)
    _check(err_local < 2.0, f"local mean error {err_local}")
    _check(err_argmax > 3.5, f"argmax error {err_argmax}")


def test_seed99_motion_is_not_the_bar() -> None:
    clip = make_clip(99, "translate", n_points=1)
    out = track_spec(_spec(clip))
    scored = score_tracks(clip, out["tracks"], out["visible"])
    _check(scored["delta"] > 50.0, str(scored))


def test_selection_clips_are_not_the_eval_clips() -> None:
    """Seeds 0 and 100 used to share a path because the phase was seed % 5."""
    cfg = yaml.safe_load((APP / "experiments" / "exp1_cpu_readout" / "config.yaml").read_text(encoding="utf-8"))
    selection = _selection_clips(cfg)
    evaluation = _eval_clips(cfg)
    known = {clip_fingerprint(clip) for clip in selection}
    repeated = [str(clip["name"]) for clip in evaluation if clip_fingerprint(clip) in known]
    _check(repeated == [], f"eval repeats selection: {repeated}")
    early = make_clip(0, "translate")
    later = make_clip(100, "translate")
    _check(not np.allclose(early["tracks"], later["tracks"]), "seed 0 still matches seed 100")


def test_negative_seed_and_pinned_generator() -> None:
    clip = make_clip(-3, "translate")
    again = make_clip(-3, "translate")
    _check(clip["tracks"].shape == (6, 16, 2), str(clip["tracks"].shape))
    _check(np.allclose(clip["tracks"], again["tracks"]), "negative seed is not stable")
    locked = make_clip(0, "translate")
    _check(
        clip_fingerprint(locked) == "ef9203e92cbc0d7f337770d3d8f82788ba411615592de3c2bce707f54ca82bbb",
        "PCG64 stream moved; the scored clips would no longer match this generator",
    )


def test_clip_is_deterministic() -> None:
    a = make_clip(4, "bounce")
    b = make_clip(4, "bounce")
    _check(np.array_equal(a["video"], b["video"]), "video")
    _check(np.allclose(a["tracks"], b["tracks"]), "tracks")
    red = make_clip(1, "translate", n_points=1, starts=np.asarray([[40.0, 40.0]]), velocity=np.zeros((1, 2)))
    pixel = red["video"][0, 40, 40]
    _check(int(pixel[0]) > int(pixel[2]) + 40, str(pixel))


def main() -> None:
    test_vendor_bytes()
    test_anchor_chunks()
    test_localize_and_heads()
    test_visibility_rules()
    test_metrics()
    test_upstream_toy_backbone()
    test_offcentre_local_mean_beats_argmax()
    test_seed99_motion_is_not_the_bar()
    test_selection_clips_are_not_the_eval_clips()
    test_negative_seed_and_pinned_generator()
    test_clip_is_deterministic()
    print("tests ok")


if __name__ == "__main__":
    main()
