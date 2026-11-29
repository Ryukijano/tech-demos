"""Small action-conditioned residual dynamics model.

The state is the object's planar pose and velocity. The action is the
scripted gripper pose and its one-frame change. Half-extents are inputs
because size is visible; mass and friction are not. The network predicts
a state delta. An untrained output layer is near zero, so the initial
predictor copies the current state, which is the static baseline's bias.
Nothing here is copied from the WorldReforge repository.
"""

from __future__ import annotations

from typing import Any

import numpy as np

STATE_DIM = 7
ACTION_DIM = 9
GEOM_DIM = 2
INPUT_DIM = STATE_DIM + ACTION_DIM + GEOM_DIM


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def states_of(ep: dict[str, np.ndarray]) -> np.ndarray:
    th = ep["th"]
    return np.stack(
        [ep["x"], ep["y"], np.cos(th), np.sin(th), ep["vx"], ep["vy"], ep["w"]],
        axis=-1,
    )


def init_params(rng: np.random.Generator, hidden: int, output_init: float) -> dict[str, np.ndarray]:
    din = INPUT_DIM
    params = {
        "W1": rng.normal(0.0, np.sqrt(2.0 / din), size=(din, hidden)),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, hidden)),
        "b2": np.zeros(hidden),
        "W3": rng.normal(0.0, output_init / np.sqrt(hidden), size=(hidden, STATE_DIM)),
        "b3": np.zeros(STATE_DIM),
    }
    return {key: value.astype(np.float64) for key, value in params.items()}


def _zeros_like(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {key: np.zeros_like(value) for key, value in params.items()}


def forward(params: dict[str, np.ndarray], x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    z1 = x @ params["W1"] + params["b1"]
    h1 = np.tanh(z1)
    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.tanh(z2)
    y = h2 @ params["W3"] + params["b3"]
    return y, (x, h1, h2)


def backward(
    params: dict[str, np.ndarray],
    cache: tuple[np.ndarray, np.ndarray, np.ndarray],
    dy: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    x, h1, h2 = cache
    grads = {
        "W3": h2.T @ dy,
        "b3": dy.sum(axis=0),
    }
    dh2 = dy @ params["W3"].T
    dz2 = dh2 * (1.0 - h2 * h2)
    grads["W2"] = h1.T @ dz2
    grads["b2"] = dz2.sum(axis=0)
    dh1 = dz2 @ params["W2"].T
    dz1 = dh1 * (1.0 - h1 * h1)
    grads["W1"] = x.T @ dz1
    grads["b1"] = dz1.sum(axis=0)
    dx = dz1 @ params["W1"].T
    return grads, dx


def _renorm_backward(d_out: np.ndarray, pre: np.ndarray) -> np.ndarray:
    """d_out is dL/d(renormalized state). pre is the pre-normalization state."""
    c = pre[:, 2]
    sn = pre[:, 3]
    n2 = c * c + sn * sn + 1e-12
    n = np.sqrt(n2)
    n3 = n2 * n
    d_c = d_out[:, 2]
    d_s = d_out[:, 3]
    dc = (d_c * (sn * sn) + d_s * (-sn * c)) / n3
    ds = (d_c * (-c * sn) + d_s * (c * c)) / n3
    d_pre = d_out.copy()
    d_pre[:, 2] = dc
    d_pre[:, 3] = ds
    return d_pre


def _apply_delta(state: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pre = state + delta
    c = pre[:, 2]
    sn = pre[:, 3]
    n = np.sqrt(c * c + sn * sn + 1e-12)
    out = pre.copy()
    out[:, 2] = c / n
    out[:, 3] = sn / n
    return out, pre


def raw_features(
    state: np.ndarray,
    grip: np.ndarray,
    grip_next: np.ndarray,
    hx: np.ndarray,
    hy: np.ndarray,
) -> np.ndarray:
    dpsi = wrap(grip_next[:, 2] - grip[:, 2])
    action = np.stack(
        [
            grip[:, 0],
            grip[:, 1],
            np.cos(grip[:, 2]),
            np.sin(grip[:, 2]),
            grip[:, 3],
            grip_next[:, 0] - grip[:, 0],
            grip_next[:, 1] - grip[:, 1],
            dpsi,
            grip_next[:, 3] - grip[:, 3],
        ],
        axis=1,
    )
    geom = np.stack([hx, hy], axis=1)
    return np.concatenate([state, action, geom], axis=1)


def normalize(raw: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (raw - mean) / std


def loss_weights(cfg: dict[str, Any]) -> np.ndarray:
    model = cfg["model"]
    return np.array(
        [
            float(model["position_weight"]),
            float(model["position_weight"]),
            float(model["angle_weight"]),
            float(model["angle_weight"]),
            float(model["velocity_weight"]),
            float(model["velocity_weight"]),
            float(model["velocity_weight"]),
        ],
        dtype=np.float64,
    )


def feature_stats(ep: dict[str, np.ndarray], max_rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    state = states_of(ep)
    n, t, _ = state.shape
    # One-step pairs, subsampled.
    starts = np.arange(t - 1)
    rows = []
    take_n = min(n, max(1, max_rows // max(len(starts), 1)))
    which = rng.choice(n, size=take_n, replace=False) if n > take_n else np.arange(n)
    for i in which:
        raw = raw_features(
            state[i, starts],
            ep["gripper"][i, starts],
            ep["gripper"][i, starts + 1],
            np.full(len(starts), ep["hx"][i]),
            np.full(len(starts), ep["hy"][i]),
        )
        rows.append(raw)
    packed = np.concatenate(rows, axis=0)
    mean = packed.mean(axis=0)
    std = packed.std(axis=0)
    std = np.maximum(std, 1e-3)
    return mean, std


def _sample_batch(
    ep: dict[str, np.ndarray],
    batch: int,
    k: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = states_of(ep)
    n, t, _ = state.shape
    if t <= k:
        raise RuntimeError(f"trajectory length {t} is shorter than unroll {k}")
    idx = rng.integers(0, n, size=batch)
    start = rng.integers(0, t - k, size=batch)
    s0 = state[idx, start]
    # (B, K+1, 7) targets including the start, and gripper (B, K+1, 4)
    targets = np.stack([state[idx, start + step] for step in range(k + 1)], axis=1)
    grip = np.stack([ep["gripper"][idx, start + step] for step in range(k + 1)], axis=1)
    hx = ep["hx"][idx]
    hy = ep["hy"][idx]
    return s0, targets, grip, hx, hy


def train_model(
    ep: dict[str, np.ndarray],
    cfg: dict[str, Any],
    seed: int,
    steps: int | None = None,
) -> dict[str, Any]:
    model = cfg["model"]
    hidden = int(model["hidden"])
    n_steps = int(model["steps"] if steps is None else steps)
    batch = int(model["batch_size"])
    k = int(cfg["data"]["unroll_k"])
    lr = float(model["lr"])
    wd = float(model["weight_decay"])
    clip = float(model["grad_clip"])
    weights = loss_weights(cfg)
    rng = np.random.Generator(np.random.PCG64(seed + 300))
    stats_rng = np.random.Generator(np.random.PCG64(seed + 301))
    mean, std = feature_stats(ep, max_rows=4000, rng=stats_rng)
    params = init_params(rng, hidden, float(model["output_init"]))
    moment = _zeros_like(params)
    second = _zeros_like(params)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history: list[float] = []
    last = float("nan")
    for step in range(1, n_steps + 1):
        s0, targets, grip, hx, hy = _sample_batch(ep, batch, k, rng)
        loss, grads = _unroll_grads(params, s0, targets, grip, hx, hy, mean, std, weights)
        # Global clip, then AdamW.
        total_sq = 0.0
        for key, grad in grads.items():
            total_sq += float(np.square(grad).sum())
        scale = 1.0
        norm = float(np.sqrt(total_sq))
        if norm > clip:
            scale = clip / (norm + 1e-12)
        for key in params:
            grad = grads[key] * scale
            moment[key] = beta1 * moment[key] + (1.0 - beta1) * grad
            second[key] = beta2 * second[key] + (1.0 - beta2) * (grad * grad)
            mhat = moment[key] / (1.0 - beta1**step)
            vhat = second[key] / (1.0 - beta2**step)
            if key.startswith("W"):
                params[key] *= 1.0 - lr * wd
            params[key] -= lr * mhat / (np.sqrt(vhat) + eps)
        last = loss
        if step == 1 or step % 100 == 0 or step == n_steps:
            history.append(float(loss))
    n_params = int(sum(value.size for value in params.values()))
    return {
        "params": params,
        "mean": mean,
        "std": std,
        "loss_final": float(last),
        "loss_history": history,
        "n_params": n_params,
    }


def _unroll_grads(
    params: dict[str, np.ndarray],
    s0: np.ndarray,
    targets: np.ndarray,
    grip: np.ndarray,
    hx: np.ndarray,
    hy: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    """K-step open-loop loss. targets[:, 0] is s0. Grip has K+1 frames."""
    k = targets.shape[1] - 1
    batch = s0.shape[0]
    # Forward, keep tapes.
    state = s0
    tapes: list[dict[str, np.ndarray]] = []
    loss = 0.0
    for step in range(k):
        raw = raw_features(state, grip[:, step], grip[:, step + 1], hx, hy)
        normed = normalize(raw, mean, std)
        delta, cache = forward(params, normed)
        nxt, pre = _apply_delta(state, delta)
        err = nxt - targets[:, step + 1]
        loss += float(np.mean(np.sum((err * err) * weights, axis=1)))
        tapes.append(
            {
                "state": state,
                "raw": raw,
                "normed": normed,
                "cache": cache,
                "delta": delta,
                "pre": pre,
                "nxt": nxt,
                "err": err,
            }
        )
        state = nxt
    loss /= k
    grads = _zeros_like(params)
    d_state = np.zeros_like(s0)
    for step in reversed(range(k)):
        tape = tapes[step]
        d_nxt = d_state + (2.0 * tape["err"] * weights) / (batch * k)
        d_pre = _renorm_backward(d_nxt, tape["pre"])
        layer_grads, d_normed = backward(params, tape["cache"], d_pre)
        for key in grads:
            grads[key] += layer_grads[key]
        d_raw = d_normed / std
        d_state = d_pre + d_raw[:, :STATE_DIM]
    return loss, grads


def predict(
    trained: dict[str, Any],
    ep: dict[str, np.ndarray],
    horizon: int,
) -> np.ndarray:
    """Open-loop object centres, shape (N, horizon, 2), for frames 1..horizon."""
    state = states_of(ep)[:, 0, :].copy()
    pred = np.zeros((state.shape[0], horizon, 2), dtype=np.float64)
    params = trained["params"]
    mean = trained["mean"]
    std = trained["std"]
    for t in range(horizon):
        raw = raw_features(state, ep["gripper"][:, t], ep["gripper"][:, t + 1], ep["hx"], ep["hy"])
        delta, _ = forward(params, normalize(raw, mean, std))
        state, _ = _apply_delta(state, delta)
        pred[:, t, 0] = state[:, 0]
        pred[:, t, 1] = state[:, 1]
    return pred


def trajectory_errors(pred_xy: np.ndarray, gt_xy: np.ndarray) -> dict[str, np.ndarray]:
    """pred and the future gt are (N, H, 2). ADE over H, FDE at the last frame."""
    err = np.linalg.norm(pred_xy - gt_xy, axis=-1)
    return {"ade": err.mean(axis=1), "fde": err[:, -1]}


def static_prediction(ep: dict[str, np.ndarray], horizon: int) -> np.ndarray:
    origin = np.stack([ep["x"][:, 0], ep["y"][:, 0]], axis=1)
    return np.repeat(origin[:, None, :], horizon, axis=1)


def check_grad(seed: int = 0) -> float:
    """Relative error of analytic dW3 versus a central difference. Synthetic batch."""
    rng = np.random.Generator(np.random.PCG64(seed))
    hidden = 8
    params = init_params(rng, hidden, 0.05)
    batch, k = 4, 2
    s0 = rng.normal(scale=0.05, size=(batch, STATE_DIM))
    s0[:, 2] = 1.0
    s0[:, 3] = 0.0
    targets = np.zeros((batch, k + 1, STATE_DIM))
    targets[:, 0] = s0
    grip = np.zeros((batch, k + 1, 4))
    for step in range(1, k + 1):
        targets[:, step] = targets[:, step - 1] + rng.normal(scale=0.01, size=(batch, STATE_DIM))
        grip[:, step] = grip[:, step - 1] + rng.normal(scale=0.01, size=(batch, 4))
    hx = np.full(batch, 0.03)
    hy = np.full(batch, 0.02)
    mean = np.zeros(INPUT_DIM)
    std = np.ones(INPUT_DIM)
    weights = np.ones(STATE_DIM)
    _, grads = _unroll_grads(params, s0, targets, grip, hx, hy, mean, std, weights)
    # One weight in the last layer.
    i, j = 1, 2
    eps = 1e-5
    params["W3"][i, j] += eps
    loss_p, _ = _unroll_grads(params, s0, targets, grip, hx, hy, mean, std, weights)
    params["W3"][i, j] -= 2 * eps
    loss_m, _ = _unroll_grads(params, s0, targets, grip, hx, hy, mean, std, weights)
    params["W3"][i, j] += eps
    numeric = (loss_p - loss_m) / (2 * eps)
    analytic = float(grads["W3"][i, j])
    denom = max(abs(numeric), abs(analytic), 1e-8)
    return abs(numeric - analytic) / denom
