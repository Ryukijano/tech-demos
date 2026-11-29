"""Generate grasps, train the three data diets, score held-out rollouts.

Seeds 0, 1 and 2 run in separate processes. Thresholds live in config.yaml
and are not read back from the results. `--probe` prints label yields and
does not train. `--smoke` checks a gradient and one tiny fit.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

import model as dynamics
import sim

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_grasp"
RAW = EXP / "raw.json"
SMOKE = EXP / "smoke.json"


def load_config() -> dict[str, Any]:
    with (EXP / "config.yaml").open() as handle:
        return yaml.safe_load(handle)


def _split_counts(n: int, n_kinds: int) -> list[int]:
    base, extra = divmod(n, n_kinds)
    return [base + (1 if i < extra else 0) for i in range(n_kinds)]


def _simulate(
    rng: np.random.Generator,
    kind: str,
    pool: list[dict[str, float]],
    n: int,
    cfg: dict[str, Any],
    scale: float = 1.0,
) -> dict[str, Any]:
    spec = sim.make_batch(rng, kind, pool, n, cfg, scale=scale)
    rolled = sim.simulate_batch(spec, cfg)
    labels = sim.label_rollouts(rolled, cfg)
    return {
        "x": rolled["x"],
        "y": rolled["y"],
        "th": rolled["th"],
        "vx": rolled["vx"],
        "vy": rolled["vy"],
        "w": rolled["w"],
        "hold": rolled["hold"],
        "gripper": rolled["gripper"],
        "label": labels,
        "hx": spec["hx"],
        "hy": spec["hy"],
        "mass": spec["mass"],
        "shape": spec["shape"],
        "mu": spec["mu"],
        "kind": spec["kind"],
        "time": rolled["time"],
    }


def _concat(parts: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [
        key
        for key, value in parts[0].items()
        if isinstance(value, np.ndarray) and key != "time"
    ]
    merged: dict[str, Any] = {key: np.concatenate([part[key] for part in parts], axis=0) for key in keys}
    merged["time"] = parts[0]["time"]
    return merged


def _take(ep: dict[str, Any], idx: np.ndarray) -> dict[str, Any]:
    taken: dict[str, Any] = {}
    for key, value in ep.items():
        if key == "time":
            taken[key] = value
        elif isinstance(value, np.ndarray):
            taken[key] = value[idx]
    return taken


def _commanded_set(
    rng: np.random.Generator,
    pool: list[dict[str, float]],
    n: int,
    kinds: list[str],
    cfg: dict[str, Any],
    scale: float = 1.0,
) -> dict[str, Any]:
    counts = _split_counts(n, len(kinds))
    parts = [_simulate(rng, kind, pool, count, cfg, scale=scale) for kind, count in zip(kinds, counts) if count]
    return _concat(parts)


def _outcome_set(
    rng: np.random.Generator,
    pool: list[dict[str, float]],
    n: int,
    kinds: list[str],
    want: set[str],
    cfg: dict[str, Any],
    scale: float = 1.0,
) -> dict[str, Any]:
    counts = _split_counts(n, len(kinds))
    parts = []
    for kind, count in zip(kinds, counts):
        if count == 0:
            continue
        parts.append(sim.roll_until(rng, kind, pool, count, want, cfg, scale=scale))
    merged = _concat(parts)
    return merged


def _score_split(
    ep: dict[str, Any],
    trained: dict[str, dict[str, Any]],
    horizon: int,
) -> dict[str, float]:
    future = np.stack([ep["x"][:, 1 : horizon + 1], ep["y"][:, 1 : horizon + 1]], axis=-1)
    static = dynamics.trajectory_errors(dynamics.static_prediction(ep, horizon), future)
    out = {
        "static": float(static["ade"].mean()),
        "static_fde": float(static["fde"].mean()),
        "n": int(ep["x"].shape[0]),
    }
    for name, model in trained.items():
        pred = dynamics.predict(model, ep, horizon)
        err = dynamics.trajectory_errors(pred, future)
        out[name] = float(err["ade"].mean())
        out[f"{name}_fde"] = float(err["fde"].mean())
    return out


def _stratified(ep: dict[str, Any], n: int) -> dict[str, Any]:
    """Take n episodes spread across the commanded kinds, in kind order."""
    total = int(ep["x"].shape[0])
    if n >= total:
        return ep
    kinds = [int(kind) for kind in np.unique(ep["kind"])]
    counts = _split_counts(n, len(kinds))
    chosen: list[np.ndarray] = []
    for kind, count in zip(kinds, counts):
        found = np.flatnonzero(ep["kind"] == kind)
        if found.size < count:
            raise RuntimeError(f"kind {kind} has {found.size} episodes, need {count}")
        chosen.append(found[:count])
    return _take(ep, np.concatenate(chosen))


def _diet(success: dict[str, Any], failure: dict[str, Any], n: int, failure_fraction: float) -> dict[str, Any]:
    n_fail = int(round(n * failure_fraction))
    n_ok = n - n_fail
    parts = []
    if n_ok:
        parts.append(_stratified(success, n_ok))
    if n_fail:
        parts.append(_stratified(failure, n_fail))
    if not parts:
        raise RuntimeError("empty diet")
    return _concat(parts)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def _showcase(ep: dict[str, Any], trained: dict[str, dict[str, Any]], index: int, horizon: int) -> dict[str, Any]:
    one = _take(ep, np.array([index]))
    pred = {name: dynamics.predict(model, one, horizon)[0] for name, model in trained.items()}
    return {
        "x": one["x"][0],
        "y": one["y"][0],
        "th": one["th"][0],
        "gripper": one["gripper"][0],
        "hx": float(one["hx"][0]),
        "hy": float(one["hy"][0]),
        "shape": float(one["shape"][0]),
        "label": int(one["label"][0]),
        "kind": int(one["kind"][0]),
        "pred": pred,
    }


def _first_index(ep: dict[str, Any], mask: np.ndarray) -> int | None:
    found = np.flatnonzero(mask)
    if found.size == 0:
        return None
    return int(found[0])


def run_seed(seed: int, cfg: dict[str, Any], with_breakpoints: bool) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    data = cfg["data"]
    n_train = int(data["n_train"])
    kinds = list(data["failure_kinds"])
    eval_kinds = list(data["eval_failure_kinds"])
    horizon = int(data["horizon"])
    seen = list(cfg["objects"]["seen"])
    unseen = list(cfg["objects"]["unseen"])
    rng_train = np.random.Generator(np.random.PCG64(seed + 1000))
    rng_eval = np.random.Generator(np.random.PCG64(seed + 2000))
    success = _simulate(rng_train, "success", seen, n_train, cfg)
    failure = _commanded_set(rng_train, seen, n_train, kinds, cfg)
    holding = sim.roll_until(
        rng_eval, "success", seen, int(data["n_holding_eval"]), {"hold"}, cfg
    )
    failure_eval = _outcome_set(
        rng_eval, seen, int(data["n_failure_eval"]), eval_kinds, {"push", "slip"}, cfg
    )
    unseen_eval = _outcome_set(
        rng_eval, unseen, int(data["n_unseen_eval"]), eval_kinds, {"push", "slip"}, cfg
    )
    diets = {
        "success": _diet(success, failure, n_train, 0.0),
        "mixed": _diet(success, failure, n_train, float(data["mix_failure_fraction"])),
        "failures_only": _diet(success, failure, n_train, 1.0),
    }
    trained = {
        name: dynamics.train_model(ep, cfg, seed=seed + 17 * (i + 1))
        for i, (name, ep) in enumerate(diets.items())
    }
    # Drop parameters before returning across processes. Scores stay.
    scores = {
        "failure": _score_split(failure_eval, trained, horizon),
        "unseen": _score_split(unseen_eval, trained, horizon),
        "holding": _score_split(holding, trained, horizon),
    }
    losses = {name: float(model["loss_final"]) for name, model in trained.items()}
    n_params = int(next(iter(trained.values()))["n_params"])
    label_counts = {
        "train_failure": {sim.LABEL_NAME[i]: int(np.sum(failure["label"] == i)) for i in range(4)},
        "eval_failure": {sim.LABEL_NAME[i]: int(np.sum(failure_eval["label"] == i)) for i in range(4)},
        "eval_unseen": {sim.LABEL_NAME[i]: int(np.sum(unseen_eval["label"] == i)) for i in range(4)},
        "eval_holding": {sim.LABEL_NAME[i]: int(np.sum(holding["label"] == i)) for i in range(4)},
    }
    showcase = None
    breakpoints = None
    if with_breakpoints:
        picks = {
            "hold": _first_index(holding, holding["label"] == 0),
            "push": _first_index(failure_eval, failure_eval["label"] == 1),
            "slip": _first_index(failure_eval, failure_eval["label"] == 2),
            "early": _first_index(failure_eval, failure_eval["kind"] == sim.KIND_INDEX["early_close"]),
        }
        showcase = {}
        for name, index in picks.items():
            if index is None:
                continue
            source = holding if name == "hold" else failure_eval
            showcase[name] = _showcase(source, trained, index, horizon)
        breakpoints = _breakpoints(cfg, seed, success, failure, failure_eval, holding, trained)
    return {
        "seed": seed,
        "scores": scores,
        "losses": losses,
        "n_params": n_params,
        "labels": label_counts,
        "showcase": showcase,
        "breakpoints": breakpoints,
    }


def _breakpoints(
    cfg: dict[str, Any],
    seed: int,
    success: dict[str, Any],
    failure: dict[str, Any],
    failure_eval: dict[str, Any],
    holding: dict[str, Any],
    trained: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    spec = cfg["breakpoints"]
    steps = int(spec["steps"])
    n_train = int(cfg["data"]["n_train"])
    horizon = int(cfg["data"]["horizon"])
    fraction_rows = []
    for fraction in spec["failure_fraction"]:
        diet = _diet(success, failure, n_train, float(fraction))
        model = dynamics.train_model(diet, cfg, seed=seed + 900 + int(float(fraction) * 100), steps=steps)
        fraction_rows.append(
            {
                "fraction": float(fraction),
                "failure": _score_split(failure_eval, {"mixed": model}, horizon),
                "holding": _score_split(holding, {"mixed": model}, horizon),
            }
        )
    scale_rows = []
    rng = np.random.Generator(np.random.PCG64(seed + 4000))
    pool = list(cfg["objects"]["seen"])
    kinds = list(cfg["data"]["eval_failure_kinds"])
    main = {name: trained[name] for name in ("success", "mixed")}
    for scale in spec["perturbation_scale"]:
        try:
            ep = _outcome_set(rng, pool, 36, kinds, {"push", "slip"}, cfg, scale=float(scale))
            scored = _score_split(ep, main, horizon)
            scored["enough"] = True
        except RuntimeError:
            ep = _commanded_set(rng, pool, 36, kinds, cfg, scale=float(scale))
            scored = _score_split(ep, main, horizon)
            scored["enough"] = False
            scored["n_push_slip"] = int(np.sum((ep["label"] == 1) | (ep["label"] == 2)))
        scale_rows.append({"scale": float(scale), **scored})
    horizon_rows = []
    for h in spec["horizon"]:
        horizon_rows.append({"horizon": int(h), "failure": _score_split(failure_eval, main, int(h))})
    return {"failure_fraction": fraction_rows, "perturbation_scale": scale_rows, "horizon": horizon_rows}


def _mean_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    splits = rows[0]["scores"].keys()
    out: dict[str, Any] = {}
    for split in splits:
        keys = rows[0]["scores"][split].keys()
        out[split] = {}
        for key in keys:
            if key == "n":
                out[split][key] = int(np.mean([row["scores"][split][key] for row in rows]))
                continue
            values = np.array([row["scores"][split][key] for row in rows], dtype=np.float64)
            out[split][key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1) if values.size > 1 else 0.0)}
    return out


def run_official(cfg: dict[str, Any]) -> dict[str, Any]:
    grad_err = dynamics.check_grad(0)
    if grad_err > 1e-4:
        raise RuntimeError(f"gradient check failed: relative error {grad_err}")
    seeds = [int(seed) for seed in cfg["seeds"]]
    started = time.perf_counter()
    # Seed 0 also builds the breakpoint curves and the rollout stills.
    context = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=len(seeds), mp_context=context) as pool:
        futures = [
            pool.submit(run_seed, seed, cfg, seed == int(cfg["breakpoints"]["seed"]))
            for seed in seeds
        ]
        rows = [future.result() for future in futures]
    rows.sort(key=lambda row: row["seed"])
    payload = {
        "grad_rel_error": grad_err,
        "seconds": time.perf_counter() - started,
        "per_seed": {str(row["seed"]): row for row in rows},
        "mean": _mean_scores(rows),
        "n_params": rows[0]["n_params"],
    }
    return payload


def run_probe(cfg: dict[str, Any]) -> None:
    started = time.perf_counter()
    yields = sim.probe_yields(cfg, seed=0, n=80)
    print(json.dumps({"seconds": time.perf_counter() - started, "yields": yields}, indent=2))


def run_smoke(cfg: dict[str, Any]) -> None:
    grad_err = dynamics.check_grad(0)
    rng = np.random.Generator(np.random.PCG64(0))
    ep = _simulate(rng, "success", list(cfg["objects"]["seen"]), 16, cfg)
    tiny = dict(cfg)
    tiny_model = dict(cfg["model"])
    tiny_model["steps"] = 3
    tiny_model["batch_size"] = 8
    tiny_model["hidden"] = 16
    tiny["model"] = tiny_model
    tiny_data = dict(cfg["data"])
    tiny_data["unroll_k"] = 2
    tiny["data"] = tiny_data
    trained = dynamics.train_model(ep, tiny, seed=0, steps=3)
    pred = dynamics.predict(trained, ep, 4)
    payload = {
        "grad_rel_error": grad_err,
        "loss_final": trained["loss_final"],
        "pred_finite": bool(np.isfinite(pred).all()),
        "note": "Smoke checks the code path. It is not the official measurement.",
    }
    SMOKE.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true", help="label yields only, no training")
    parser.add_argument("--smoke", action="store_true", help="gradient check and a 3-step fit")
    args = parser.parse_args()
    cfg = load_config()
    if args.probe:
        run_probe(cfg)
        return
    if args.smoke:
        run_smoke(cfg)
        return
    payload = run_official(cfg)
    RAW.write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    print(f"wrote {RAW} in {payload['seconds']:.1f}s")


if __name__ == "__main__":
    main()
