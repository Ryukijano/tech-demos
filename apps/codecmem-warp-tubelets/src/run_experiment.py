"""Pre-registered CodecMem toy. Seeds 0/1/2 are the official run."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import codec
import synth

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_tubelets"
CFG_PATH = EXP / "config.yaml"


def _load() -> dict[str, Any]:
    with CFG_PATH.open() as handle:
        return yaml.safe_load(handle)


def _k_max(cfg: dict[str, Any]) -> int:
    geo = cfg["geometry"]
    cells = (geo["height"] // geo["tile"]) * (geo["width"] // geo["tile"])
    return int(np.floor(geo["k_fraction_of_dense_window"] * cells * geo["window"]))


def _eval_index(n_frames: int, last: int) -> list[int]:
    start = max(1, n_frames - last)
    return list(range(start, n_frames))


def _rmse(
    tubes: list[codec.Tubelet],
    gt_xy: np.ndarray,
    frames_idx: list[int],
    color: np.ndarray,
    tol: float,
    min_pixels: int,
    miss: float,
) -> float:
    sq: list[float] = []
    for t in frames_idx:
        hit = codec.sprite_centroid(tubes, t, color, tol, min_pixels)
        if hit is None:
            sq.append(miss * miss)
            continue
        dy = hit[0] - float(gt_xy[t, 0])
        dx = hit[1] - float(gt_xy[t, 1])
        sq.append(dy * dy + dx * dx)
    return float(np.sqrt(np.mean(sq)))


def _dense_tubes(frames: np.ndarray, frames_idx: list[int], tile: int) -> list[codec.Tubelet]:
    found: list[codec.Tubelet] = []
    for t in frames_idx:
        found.extend(codec.dense_patches(frames[t], t, tile))
    return found


def _encode_pair(
    frames: np.ndarray,
    cfg: dict[str, Any],
    k_cap: int,
    use_gate: bool,
    match: list[int] | None,
    mode: str,
) -> tuple[np.ndarray, list[codec.Tubelet], list[int], float]:
    geo = cfg["geometry"]
    scales = tuple(int(s) for s in geo["scales"])
    started = time.perf_counter()
    recon, tubes, per = codec.encode_clip(
        frames,
        mode=mode,
        window=int(geo["window"]),
        tile=int(geo["tile"]),
        radius=int(geo["flow_radius"]),
        gamma_db=float(geo["gamma_db"]),
        k_max=k_cap,
        scales=scales,
        match_k=match,
        use_gate=use_gate,
        psnr_cap=float(geo["psnr_cap_db"]),
        mae_gain=float(geo["flow_mae_gain"]),
    )
    return recon, tubes, per, time.perf_counter() - started


def _score_clip(
    frames: np.ndarray,
    gt_xy: np.ndarray,
    cfg: dict[str, Any],
    k_cap: int,
    use_gate: bool,
) -> dict[str, Any]:
    geo = cfg["geometry"]
    tile = int(geo["tile"])
    tol = float(geo["probe_color_tol"])
    min_pixels = int(geo["probe_min_pixels"])
    miss = float(geo["probe_miss_px"])
    cap = float(geo["psnr_cap_db"])
    idx = _eval_index(frames.shape[0], int(geo["eval_last_frames"]))
    recon_c, tubes_c, per_c, seconds = _encode_pair(frames, cfg, k_cap, use_gate, None, "codec")
    recon_u, tubes_u, per_u, _ = _encode_pair(frames, cfg, k_cap, False, per_c, "uniform")
    recon_n, tubes_n, per_n, _ = _encode_pair(frames, cfg, k_cap, use_gate, per_c, "nowarp")
    dense_tubes = _dense_tubes(frames, idx, tile)
    color = synth.RED
    dense_tokens = codec.dense_token_count(frames, tile)

    def pack(recon: np.ndarray, tubes: list[codec.Tubelet], mode: str) -> dict[str, float]:
        if mode == "dense":
            tokens = dense_tokens
            score = cap
        else:
            tokens = float(codec.codec_token_count(frames, tubes, tile))
            score = codec.psnr(recon[1:], frames[1:], cap=cap)
        return {
            "psnr": float(score),
            "tokens": float(tokens),
            "probe_rmse": _rmse(tubes, gt_xy, idx, color, tol, min_pixels, miss),
        }

    out = {
        "codec": pack(recon_c, tubes_c, "codec"),
        "uniform": pack(recon_u, tubes_u, "uniform"),
        "nowarp": pack(recon_n, tubes_n, "nowarp"),
        "dense": pack(frames, dense_tubes, "dense"),
        "encode_s": seconds,
        "fps": frames.shape[0] / seconds if seconds > 0 else 0.0,
        "per_window": per_c,
        "frames": int(frames.shape[0]),
    }
    out["codec"]["ratio"] = out["codec"]["tokens"] / dense_tokens
    return out, recon_c, recon_u, tubes_c


def _sweep_clip(frames: np.ndarray, gt_xy: np.ndarray, cfg: dict[str, Any]) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for k in cfg["geometry"]["sweep_k"]:
        scored, _, _, _ = _score_clip(frames, gt_xy, cfg, int(k), False)
        rows.append(
            {
                "k": int(k),
                "codec_tokens": scored["codec"]["tokens"],
                "codec_psnr": scored["codec"]["psnr"],
                "uniform_psnr": scored["uniform"]["psnr"],
                "nowarp_psnr": scored["nowarp"]["psnr"],
                "codec_probe": scored["codec"]["probe_rmse"],
                "uniform_probe": scored["uniform"]["probe_rmse"],
                "nowarp_probe": scored["nowarp"]["probe_rmse"],
                "ratio": scored["codec"]["ratio"],
            }
        )
    return rows


def _run_seed(seed: int) -> dict[str, Any]:
    cfg = _load()
    geo = cfg["geometry"]
    k_cap = _k_max(cfg)
    clips: list[dict[str, Any]] = []
    preview: dict[str, Any] | None = None
    for kind in cfg["kinds"]:
        spec = synth.main_spec(kind, int(geo["frames"]), int(geo["height"]), int(geo["width"]), int(geo["sprite_size"]))
        rendered = synth.render(spec, seed)
        scored, recon_c, recon_u, tubes_c = _score_clip(
            rendered["frames"], rendered["gt_xy"], cfg, k_cap, True
        )
        clips.append({"kind": kind, "seed": seed, **scored, "sweep": _sweep_clip(rendered["frames"], rendered["gt_xy"], cfg)})
        if seed == 0 and kind == "scroll_h":
            preview = _preview(rendered["frames"], recon_c, recon_u, tubes_c, scored)
    return {"seed": seed, "clips": clips, "preview": preview}


def _preview(
    frames: np.ndarray,
    recon: np.ndarray,
    uniform: np.ndarray,
    tubes: list[codec.Tubelet],
    scored: dict[str, Any],
) -> dict[str, Any]:
    boxes: list[list[dict[str, int]]] = []
    for t in range(frames.shape[0]):
        row = []
        for tube in tubes:
            n = int(tube.thumb.shape[0])
            if tube.t0 <= t < tube.t0 + n:
                row.append({"y": int(tube.y), "x": int(tube.x), "s": int(tube.s)})
        boxes.append(row)
    return {
        "gt": frames.astype(np.float32),
        "recon": recon.astype(np.float32),
        "uniform": uniform.astype(np.float32),
        "boxes": boxes,
        "psnr": scored["codec"]["psnr"],
        "ratio": scored["codec"]["ratio"],
        "fps": scored["fps"],
    }


def _breakpoint_specs(cfg: dict[str, Any]) -> list[synth.Spec]:
    geo = cfg["geometry"]
    h, w = int(geo["height"]), int(geo["width"])
    frames = int(geo["frames"])
    size = int(geo["sprite_size"])
    return [
        synth.Spec("fast_6px", frames, h, w, (0, 1), (0, 6), sprite_size=size),
        synth.Spec("fast_12px", frames, h, w, (0, 1), (0, 12), sprite_size=size),
        synth.Spec("occlusion", frames, h, w, (0, 1), (1, 0), occlude=True, sprite_size=size),
        synth.Spec("disocclusion", frames, h, w, (0, 1), (1, 0), (0, 1), 24, sprite_size=size),
        synth.Spec("scene_cut", frames, h, w, (0, 1), (1, 0), cut_at=24, sprite_size=size),
        synth.Spec("noise_0.08", frames, h, w, (0, 1), (1, 0), noise=0.08, sprite_size=size),
        synth.Spec("subpixel_0.5", frames, h, w, (0, 1), (0.5, 0.0), sprite_size=size),
        synth.Spec("static_bg", frames, h, w, (0, 0), (1, 0), sprite_size=size),
        synth.Spec("long_193", 193, h, w, (0, 1), (1, 0), sprite_size=size),
    ]


def _run_breakpoint(spec: synth.Spec) -> dict[str, Any]:
    cfg = _load()
    rendered = synth.render(spec, 0)
    scored, _, _, _ = _score_clip(rendered["frames"], rendered["gt_xy"], cfg, _k_max(cfg), True)
    keep = {key: scored[key] for key in ("codec", "uniform", "nowarp", "dense", "encode_s", "fps", "frames")}
    return {"name": spec.name, "seed": 0, **keep}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items() if k != "preview"}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _smoke(cfg: dict[str, Any]) -> None:
    geo = cfg["geometry"]
    spec = synth.main_spec("scroll_h", 17, int(geo["height"]), int(geo["width"]), int(geo["sprite_size"]))
    rendered = synth.render(spec, 99)
    scored, _, _, _ = _score_clip(rendered["frames"], rendered["gt_xy"], cfg, _k_max(cfg), True)
    print(
        json.dumps(
            {
                "smoke_seed": 99,
                "psnr": scored["codec"]["psnr"],
                "ratio": scored["codec"]["ratio"],
                "probe": scored["codec"]["probe_rmse"],
                "uniform_psnr": scored["uniform"]["psnr"],
                "nowarp_psnr": scored["nowarp"]["psnr"],
                "fps": scored["fps"],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = _load()
    if args.smoke:
        _smoke(cfg)
        return
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        seeds = list(pool.map(_run_seed, [int(s) for s in cfg["seeds"]]))
        breaks = list(pool.map(_run_breakpoint, _breakpoint_specs(cfg)))
    preview = None
    for seed_row in seeds:
        if seed_row.get("preview") is not None:
            preview = seed_row["preview"]
    payload = {
        "exp_id": cfg["exp_id"],
        "k_max": _k_max(cfg),
        "thresholds": cfg["thresholds"],
        "seeds": _jsonable(seeds),
        "breakpoints": _jsonable(breaks),
        "wall_s": time.perf_counter() - started,
    }
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "raw.json").write_text(json.dumps(payload, indent=2) + "\n")
    if preview is not None:
        np.savez_compressed(
            EXP / "preview.npz",
            gt=preview["gt"],
            recon=preview["recon"],
            uniform=preview["uniform"],
        )
        (EXP / "preview_boxes.json").write_text(
            json.dumps(
                {
                    "boxes": preview["boxes"],
                    "psnr": preview["psnr"],
                    "ratio": preview["ratio"],
                    "fps": preview["fps"],
                }
            )
        )
    print(f"wrote {EXP / 'raw.json'} in {payload['wall_s']:.1f}s")


if __name__ == "__main__":
    main()
