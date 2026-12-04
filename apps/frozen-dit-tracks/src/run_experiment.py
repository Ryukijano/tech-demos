"""Select beta and visibility on 20 clips, then score seeds 0/1/2.

Thresholds are read from config.yaml and copied into raw.json. This script
does not decide PASS or FAIL.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from frozen_dit_tracks.visibility import search_grid, visible_mask

from metrics import snap_token_centres
from readout import force_query_visible, score_tracks, track_spec
from synth import clip_fingerprint, make_clip

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_readout"
CONFIG_PATH = EXP / "config.yaml"


def _load() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _json_thr(threshold: Any) -> Any:
    if threshold is None:
        return None
    if isinstance(threshold, tuple):
        return [float(item) for item in threshold]
    return float(threshold)


def _spec(clip: dict[str, Any], beta: float, window: int, standin: dict[str, Any], geometry: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": int(clip["seed"]),
        "video": clip["video"],
        "queries": clip["queries"],
        "height": int(geometry["height"]),
        "width": int(geometry["width"]),
        "beta": float(beta),
        "window": int(window),
        "visibility": "always",
        "threshold": 0.0,
        "pool_sigma": float(clip["pool_sigma"]),
        "color_scale": float(standin["color_scale"]),
        "noise_std": float(standin["noise_std"]),
        "head1_scale": float(standin["head1_scale"]),
    }


def _map(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    torch.set_num_threads(1)
    if len(specs) <= 1:
        return [track_spec(spec) for spec in specs]
    workers = min(4, len(specs))
    context = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(track_spec, specs, chunksize=1))


def _selection_clips(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    standin = cfg["standin"]
    kinds = list(cfg["selection"]["kinds"])
    clips = []
    for index, seed in enumerate(cfg["selection"]["seeds"]):
        kind = kinds[index % len(kinds)]
        clips.append(
            make_clip(
                int(seed),
                kind,
                frames=int(cfg["geometry"]["frames"]),
                n_points=int(cfg["geometry"]["points"]),
                radius=float(standin["paint_radius"]),
                pool_sigma=float(standin["pool_sigma"]),
            )
        )
    return clips


def _eval_clips(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    standin = cfg["standin"]
    clips = []
    for seed in cfg["eval"]["seeds"]:
        for kind in cfg["eval"]["kinds"]:
            clips.append(
                make_clip(
                    int(seed),
                    str(kind),
                    frames=int(cfg["geometry"]["frames"]),
                    n_points=int(cfg["geometry"]["points"]),
                    radius=float(standin["paint_radius"]),
                    pool_sigma=float(standin["pool_sigma"]),
                )
            )
    return clips


def _breakpoint_clip(case: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    standin = cfg["standin"]
    kwargs: dict[str, Any] = {
        "frames": int(case.get("frames", cfg["geometry"]["frames"])),
        "n_points": int(case.get("n_points", cfg["geometry"]["points"])),
        "radius": float(case.get("radius", standin["paint_radius"])),
        "noise": float(case.get("noise", 0.0)),
        "duplicate_color": bool(case.get("duplicate_color", False)),
        "speed_scale": float(case.get("speed_scale", 1.0)),
        "pool_sigma": float(case.get("pool_sigma", standin["pool_sigma"])),
    }
    if "occlude_span" in case:
        span = case["occlude_span"]
        kwargs["occlude_span"] = (int(span[0]), int(span[1]))
    if "starts" in case:
        kwargs["starts"] = np.asarray(case["starts"], dtype=np.float64)
    if "velocity" in case:
        kwargs["velocity"] = np.asarray(case["velocity"], dtype=np.float64)
    return make_clip(0, str(case.get("kind", "translate")), **kwargs)


def _mask(clip: dict[str, Any], out: dict[str, Any], rule: str, threshold: Any) -> np.ndarray:
    if rule == "always":
        visible = np.ones(out["scores"].shape, dtype=bool)
    else:
        visible = visible_mask(out["scores"], out["cycle_err"], rule, threshold)
    return force_query_visible(clip, visible)


def _select_beta(clips: list[dict[str, Any]], outputs: list[dict[str, Any]], betas: list[float]) -> tuple[float, list[dict[str, float]]]:
    per_beta: list[dict[str, float]] = []
    n_clips = len(clips)
    best_beta = float(betas[0])
    best_delta = -1.0
    for index, beta in enumerate(betas):
        group = outputs[index * n_clips : (index + 1) * n_clips]
        deltas = []
        for clip, out in zip(clips, group):
            visible = _mask(clip, out, "always", 0.0)
            deltas.append(score_tracks(clip, out["tracks"], visible)["delta"])
        mean_delta = float(np.mean(deltas))
        per_beta.append({"beta": float(beta), "delta": mean_delta})
        if mean_delta > best_delta + 1e-9 or (abs(mean_delta - best_delta) <= 1e-9 and float(beta) < best_beta):
            best_delta = mean_delta
            best_beta = float(beta)
    return best_beta, per_beta


def _rule_rank(rule: str) -> int:
    if rule == "combo":
        return 0
    if rule == "always":
        return 1
    return 2


def _thr_sum(threshold: Any) -> float:
    if threshold is None:
        return 0.0
    if isinstance(threshold, tuple):
        return float(sum(threshold))
    return float(threshold)


def _select_visibility(
    clips: list[dict[str, Any]], outputs: list[dict[str, Any]]
) -> tuple[str, Any, dict[str, Any]]:
    rules = ("raw", "median3", "cycle", "cycle_median3", "combo", "always")
    best_per: dict[str, Any] = {}
    winner: tuple[float, int, str, float, Any] | None = None
    for rule in rules:
        grid: list[Any] = [None] if rule == "always" else list(search_grid(rule))
        best_aj = -1.0
        best_thr: Any = None
        for threshold in grid:
            scores = []
            for clip, out in zip(clips, outputs):
                visible = _mask(clip, out, rule, 0.0 if threshold is None else threshold)
                scores.append(score_tracks(clip, out["tracks"], visible)["aj"])
            aj = float(np.mean(scores))
            if aj > best_aj:
                best_aj = aj
                best_thr = threshold
        best_per[rule] = {"aj": best_aj, "threshold": _json_thr(best_thr)}
        key = (-best_aj, _rule_rank(rule), rule, _thr_sum(best_thr))
        if winner is None or key < winner[:4]:
            winner = (key[0], key[1], rule, key[3], best_thr)
    if winner is None:
        raise RuntimeError("no visibility rule")
    return winner[2], winner[4], best_per


def _row(clip: dict[str, Any], full: dict[str, Any], argmax: dict[str, Any], visible: np.ndarray) -> dict[str, Any]:
    readout = score_tracks(clip, full["tracks"], visible)
    snapped = snap_token_centres(full["tracks"], stride=16, size=int(clip["video"].shape[1]))
    rounded = score_tracks(clip, snapped, visible)
    argmax_scores = score_tracks(clip, argmax["tracks"], visible)
    query_xy = np.stack((clip["queries"][:, 2], clip["queries"][:, 1]), axis=-1).astype(np.float32)
    frames = full["tracks"].shape[1]
    static_tracks = np.repeat(query_xy[:, None, :], frames, axis=1)
    static_scores = score_tracks(clip, static_tracks, visible)
    return {
        "seed": int(clip["seed"]),
        "kind": str(clip["kind"]),
        "name": str(clip["name"]),
        "readout_delta": readout["delta"],
        "readout_aj": readout["aj"],
        "readout_oa": readout["oa"],
        "argmax_delta": argmax_scores["delta"],
        "argmax_aj": argmax_scores["aj"],
        "rounded_delta": rounded["delta"],
        "rounded_aj": rounded["aj"],
        "static_delta": static_scores["delta"],
        "static_aj": static_scores["aj"],
        "forwards": int(full["forwards"]),
        "seconds": float(full["seconds"]),
    }


def _preview(clip: dict[str, Any], full: dict[str, Any], argmax: dict[str, Any]) -> dict[str, Any]:
    return {
        "seed": int(clip["seed"]),
        "kind": str(clip["kind"]),
        "tracks": np.round(full["tracks"], 3).tolist(),
        "visible": full["visible"].astype(int).tolist(),
        "argmax_tracks": np.round(argmax["tracks"], 3).tolist(),
    }


def _case_clip_kwargs_name(case: dict[str, Any]) -> str:
    return str(case["id"])


def main() -> None:
    smoke = "--smoke" in sys.argv
    cfg = _load()
    standin = cfg["standin"]
    geometry = cfg["geometry"]
    started = time.perf_counter()
    if smoke:
        clip = _selection_clips(cfg)[0]
        out = track_spec(_spec(clip, 0.0, 5, standin, geometry))
        print(f"smoke {clip['name']} forwards {out['forwards']} seconds {out['seconds']:.3f}")
        return
    sel_clips = _selection_clips(cfg)
    eval_clips = _eval_clips(cfg)
    sel_ids = {clip_fingerprint(clip) for clip in sel_clips}
    overlap = [str(clip["name"]) for clip in eval_clips if clip_fingerprint(clip) in sel_ids]
    if overlap:
        raise SystemExit(f"eval clips repeat the selection set: {overlap}")
    betas = [float(beta) for beta in cfg["selection"]["betas"]]
    sel_specs = [_spec(clip, beta, 5, standin, geometry) for beta in betas for clip in sel_clips]
    sel_outs = _map(sel_specs)
    beta, beta_sweep = _select_beta(sel_clips, sel_outs, betas)
    chosen = sel_outs[betas.index(beta) * len(sel_clips) : (betas.index(beta) + 1) * len(sel_clips)]
    rule, threshold, rule_table = _select_visibility(sel_clips, chosen)
    print(f"selected beta {beta} visibility {rule} threshold {_json_thr(threshold)}")

    eval_specs = []
    for clip in eval_clips:
        eval_specs.append(_spec(clip, beta, int(cfg["eval"]["window"]), standin, geometry))
        eval_specs.append(_spec(clip, beta, int(cfg["eval"]["argmax_window"]), standin, geometry))
    eval_outs = _map(eval_specs)
    rows = []
    preview = None
    for index, clip in enumerate(eval_clips):
        full = eval_outs[2 * index]
        argmax = eval_outs[2 * index + 1]
        visible = _mask(clip, full, rule, 0.0 if threshold is None else threshold)
        rows.append(_row(clip, full, argmax, visible))
        if int(clip["seed"]) == 0 and clip["kind"] == "translate":
            preview = _preview(clip, full, argmax)
            preview["visible"] = visible.astype(int).tolist()

    cases = list(cfg["breakpoints"])
    case_clips = [_breakpoint_clip(case, cfg) for case in cases]
    case_specs = []
    for clip in case_clips:
        case_specs.append(_spec(clip, beta, 5, standin, geometry))
        case_specs.append(_spec(clip, beta, 1, standin, geometry))
    case_outs = _map(case_specs)
    breakpoints = []
    for index, case in enumerate(cases):
        clip = case_clips[index]
        full = case_outs[2 * index]
        argmax = case_outs[2 * index + 1]
        visible = _mask(clip, full, rule, 0.0 if threshold is None else threshold)
        row = _row(clip, full, argmax, visible)
        row["id"] = _case_clip_kwargs_name(case)
        breakpoints.append(row)

    payload = {
        "config_sha256": hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
        "thresholds": cfg["thresholds"],
        "selection": {
            "beta": beta,
            "visibility": rule,
            "threshold": _json_thr(threshold),
            "beta_sweep": beta_sweep,
            "rules": rule_table,
            "n_clips": len(sel_clips),
            "clips": [str(clip["name"]) for clip in sel_clips],
        },
        "clips": rows,
        "preview": preview,
        "breakpoints": breakpoints,
        "wall_s": time.perf_counter() - started,
    }
    (EXP / "raw.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    deltas = [row["readout_delta"] for row in rows]
    print(f"eval mean delta {float(np.mean(deltas)):.2f} over {len(rows)} clips in {payload['wall_s']:.1f}s")
    print("wrote", EXP / "raw.json")


if __name__ == "__main__":
    main()
