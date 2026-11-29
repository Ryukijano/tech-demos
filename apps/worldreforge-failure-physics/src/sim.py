"""Planar penalty-contact gripper and a free object.

Clean-room tabletop. Nothing is copied from WorldReforge. A kinematic
two-finger gripper follows a scripted grasp. The object is a box or a
disk. Fingers are circles. Contact is a capped spring-damper plus
Coulomb friction. A grasp locks the object to the wrist only when the
two contacts push from opposite sides and the wrist is aligned. That is
the holding constraint. A lateral miss, a rotated wrist, or a gripper
that closes early or late does not satisfy it, so the same contact law
produces a push, a slip, or a miss.

Units are metres, seconds, and kilograms. Integration is semi-implicit
Euler, vectorized across episodes.
"""

from __future__ import annotations

from typing import Any

import numpy as np

KINDS = ("success", "position", "orientation", "early_close", "late_close")
KIND_INDEX = {name: i for i, name in enumerate(KINDS)}


def wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _object_table(cfg: dict[str, Any], which: str) -> list[dict[str, float]]:
    return list(cfg["objects"][which])


def sample_object(rng: np.random.Generator, pool: list[dict[str, float]]) -> dict[str, float]:
    pick = pool[int(rng.integers(0, len(pool)))]
    shape = str(pick["shape"])
    if shape == "disk":
        radius = float(pick["radius_m"])
        hx = radius
        hy = radius
    elif shape == "box":
        radius = 0.0
        hx = float(pick["hx_m"])
        hy = float(pick["hy_m"])
    else:
        raise ValueError(f"unknown shape {shape}")
    return {
        "shape": shape,
        "mass": float(pick["mass_kg"]),
        "hx": hx,
        "hy": hy,
        "radius": radius if shape == "disk" else 0.0,
        "mu": float(pick["mu"]),
    }


def make_batch(
    rng: np.random.Generator,
    kind: str,
    pool: list[dict[str, float]],
    n: int,
    cfg: dict[str, Any],
    scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """Sample n scripts of one perturbation kind. scale multiplies offsets."""
    if kind not in KIND_INDEX:
        raise ValueError(kind)
    phys = cfg["physics"]
    pert = cfg["perturbation"]
    noise_xy = float(cfg["scene"]["init_xy_noise_m"])
    noise_th = float(cfg["scene"]["init_yaw_noise_rad"])
    rows: list[dict[str, float]] = [sample_object(rng, pool) for _ in range(n)]
    init_x = rng.normal(0.0, noise_xy, size=n)
    init_y = rng.normal(0.0, noise_xy, size=n)
    init_th = rng.normal(0.0, noise_th, size=n)
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    pos_lo, pos_hi = pert["position_offset_m"]
    yaw_lo, yaw_hi = pert["orientation_offset_rad"]
    pos_off = np.zeros(n, dtype=np.float64)
    yaw_off = np.zeros(n, dtype=np.float64)
    if kind == "success":
        # Small seating error so the pinch is not perfectly centered.
        pos_off = rng.normal(0.0, float(pert["success_lateral_std_m"]), size=n)
        yaw_off = rng.normal(0.0, float(pert["success_yaw_std_rad"]), size=n)
    elif kind == "position":
        pos_off = rng.uniform(pos_lo, pos_hi, size=n) * sign * scale
    elif kind == "orientation":
        yaw_off = rng.uniform(yaw_lo, yaw_hi, size=n) * sign * scale
    elif kind in ("early_close", "late_close"):
        pass
    else:
        raise ValueError(kind)
    psi = init_th + yaw_off
    shapes = np.array([0.0 if row["shape"] == "box" else 1.0 for row in rows], dtype=np.float64)
    return {
        "kind": np.full(n, KIND_INDEX[kind], dtype=np.int64),
        "mass": np.array([row["mass"] for row in rows], dtype=np.float64),
        "hx": np.array([row["hx"] for row in rows], dtype=np.float64),
        "hy": np.array([row["hy"] for row in rows], dtype=np.float64),
        "radius": np.array([row["radius"] for row in rows], dtype=np.float64),
        "mu": np.array([row["mu"] for row in rows], dtype=np.float64),
        "shape": shapes,
        "init_x": init_x,
        "init_y": init_y,
        "init_th": init_th,
        "psi": psi,
        "pos_off": pos_off,
        "yaw_off": yaw_off,
        "rf": np.full(n, float(phys["finger_radius_m"]), dtype=np.float64),
    }


def _pinch_opening(batch: dict[str, np.ndarray], cfg: dict[str, Any]) -> np.ndarray:
    phys = cfg["physics"]
    rf = float(phys["finger_radius_m"])
    overlap = float(phys["pinch_overlap_m"])
    half = np.empty(batch["mass"].shape[0], dtype=np.float64)
    disk = batch["shape"] > 0.5
    half[disk] = batch["radius"][disk]
    # Aligned box: lateral axis matches the object's y axis when psi ≈ th.
    half[~disk] = batch["hy"][~disk]
    return 2.0 * half + 2.0 * rf - overlap


def gripper_trajectory(batch: dict[str, np.ndarray], times: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    """Scripted wrist pose. times is (T,), outputs are (N, T)."""
    scene = cfg["scene"]
    n = batch["mass"].shape[0]
    t = times[None, :]
    kind = batch["kind"][:, None]
    c = np.cos(batch["psi"])[:, None]
    s = np.sin(batch["psi"])[:, None]
    approach_x = c
    approach_y = s
    lat_x = -s
    lat_y = c
    origin_x = batch["init_x"][:, None]
    origin_y = batch["init_y"][:, None]
    start_reach = float(scene["start_reach_m"])
    travel = float(scene["transport_m"])
    pos_off = batch["pos_off"][:, None]
    pinch = _pinch_opening(batch, cfg)[:, None]
    wide = float(scene["open_width_m"])
    shut = float(scene["early_shut_width_m"])
    # Default success timing.
    t_app = float(scene["t_approach_s"])
    t_close0 = float(scene["t_close_s"][0])
    t_close1 = float(scene["t_close_s"][1])
    t_tr0 = float(scene["t_transport_s"][0])
    t_tr1 = float(scene["t_transport_s"][1])
    goal_past = np.zeros((n, 1), dtype=np.float64)
    open_start = np.full((n, 1), wide)
    open_end = pinch
    close0 = np.full((n, 1), t_close0)
    close1 = np.full((n, 1), t_close1)
    app_end = np.full((n, 1), t_app)
    # Position misses, and the small success seating error, shift the path.
    shift_kind = (kind == KIND_INDEX["position"]) | (kind == KIND_INDEX["success"])
    lat_shift = np.where(shift_kind, pos_off, 0.0)
    # Orientation is already in psi. Early close shuts before contact and drives in.
    early = kind == KIND_INDEX["early_close"]
    late = kind == KIND_INDEX["late_close"]
    goal_past = np.where(early, float(scene["early_past_m"]), goal_past)
    goal_past = np.where(late, float(scene["late_past_m"]), goal_past)
    # A rotated jaw stops short of the centre so the fingers meet a face
    # or a corner instead of surrounding the object and twisting it shut.
    orient = kind == KIND_INDEX["orientation"]
    goal_past = np.where(orient, -float(scene["orientation_short_m"]), goal_past)
    open_end = np.where(early, shut, open_end)
    close0 = np.where(early, float(scene["early_close_s"][0]), close0)
    close1 = np.where(early, float(scene["early_close_s"][1]), close1)
    app_end = np.where(late, float(scene["late_approach_s"]), app_end)
    close0 = np.where(late, float(scene["late_close_s"][0]), close0)
    close1 = np.where(late, float(scene["late_close_s"][1]), close1)

    u_app = _smooth((t - 0.0) / np.maximum(app_end, 1e-6))
    goal_x = origin_x + approach_x * goal_past + lat_x * lat_shift
    goal_y = origin_y + approach_y * goal_past + lat_y * lat_shift
    start_x = goal_x - approach_x * (start_reach + np.maximum(goal_past, 0.0))
    start_y = goal_y - approach_y * (start_reach + np.maximum(goal_past, 0.0))
    gx = start_x + u_app * (goal_x - start_x)
    gy = start_y + u_app * (goal_y - start_y)
    u_tr = _smooth((t - t_tr0) / max(t_tr1 - t_tr0, 1e-6))
    # Transport along the lateral axis, after the approach.
    gx = gx + u_tr * lat_x * travel
    gy = gy + u_tr * lat_y * travel
    u_cl = _smooth((t - close0) / np.maximum(close1 - close0, 1e-6))
    opening = open_start + u_cl * (open_end - open_start)
    psi = np.broadcast_to(batch["psi"][:, None], gx.shape).copy()
    return {"gx": gx, "gy": gy, "psi": psi, "opening": opening}


def _rot_local_to_world(lx: np.ndarray, ly: np.ndarray, c: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return lx * c - ly * s, lx * s + ly * c


def _box_circle(
    lx: np.ndarray,
    ly: np.ndarray,
    hx: np.ndarray,
    hy: np.ndarray,
    rf: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Circle center in the box frame. Returns pen, n_local_x, n_local_y, r_x, r_y.

    n_local is the direction of the contact force on the box.
    """
    qx = np.clip(lx, -hx, hx)
    qy = np.clip(ly, -hy, hy)
    cx = lx - qx
    cy = ly - qy
    dist = np.hypot(cx, cy)
    inside = (np.abs(lx) <= hx) & (np.abs(ly) <= hy)
    safe = np.maximum(dist, 1e-12)
    n_out_x = np.where(dist > 1e-12, -cx / safe, 0.0)
    n_out_y = np.where(dist > 1e-12, -cy / safe, 0.0)
    pen_out = rf - dist
    # Inside: expel the finger through the nearest face. The box moves the other way.
    d_px = hx - lx
    d_nx = lx + hx
    d_py = hy - ly
    d_ny = ly + hy
    dists = np.stack([d_px, d_nx, d_py, d_ny], axis=0)
    face = np.argmin(dists, axis=0)
    depth = np.take_along_axis(dists, face[None, :], axis=0)[0]
    n_in_x = np.where(face == 0, -1.0, np.where(face == 1, 1.0, 0.0))
    n_in_y = np.where(face == 2, -1.0, np.where(face == 3, 1.0, 0.0))
    pen_in = rf + depth
    pen = np.where(inside, pen_in, pen_out)
    nx = np.where(inside, n_in_x, n_out_x)
    ny = np.where(inside, n_in_y, n_out_y)
    # Contact point in the box frame.
    r_out_x = qx
    r_out_y = qy
    r_in_x = np.where(face == 0, hx, np.where(face == 1, -hx, np.clip(lx, -hx, hx)))
    r_in_y = np.where(face == 2, hy, np.where(face == 3, -hy, np.clip(ly, -hy, hy)))
    rx = np.where(inside, r_in_x, r_out_x)
    ry = np.where(inside, r_in_y, r_out_y)
    pen = np.where(pen > 0.0, pen, 0.0)
    return pen, nx, ny, rx, ry


def _disk_circle(
    dx: np.ndarray,
    dy: np.ndarray,
    radius: np.ndarray,
    rf: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dist = np.hypot(dx, dy)
    safe = np.maximum(dist, 1e-12)
    pen = radius + rf - dist
    # Force on the disk points from the finger toward the centre.
    nx = np.where(dist > 1e-12, -dx / safe, 1.0)
    ny = np.where(dist > 1e-12, -dy / safe, 0.0)
    rx = -nx * radius
    ry = -ny * radius
    pen = np.where(pen > 0.0, pen, 0.0)
    return pen, nx, ny, rx, ry


def _finger_force(
    x: np.ndarray,
    y: np.ndarray,
    th: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    w: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    fvx: np.ndarray,
    fvy: np.ndarray,
    batch: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    phys = cfg["physics"]
    rf = float(phys["finger_radius_m"])
    c = np.cos(th)
    s = np.sin(th)
    dx = fx - x
    dy = fy - y
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    pen_b, nlx_b, nly_b, rlx_b, rly_b = _box_circle(lx, ly, batch["hx"], batch["hy"], rf)
    pen_d, nx_d, ny_d, rx_d, ry_d = _disk_circle(dx, dy, batch["radius"], rf)
    disk = batch["shape"] > 0.5
    pen = np.where(disk, pen_d, pen_b)
    if np.any(disk):
        nx = np.where(disk, nx_d, 0.0)
        ny = np.where(disk, ny_d, 0.0)
        rx = np.where(disk, rx_d, 0.0)
        ry = np.where(disk, ry_d, 0.0)
    else:
        nx = np.zeros_like(x)
        ny = np.zeros_like(y)
        rx = np.zeros_like(x)
        ry = np.zeros_like(y)
    box = ~disk
    if np.any(box):
        bx, by = _rot_local_to_world(nlx_b, nly_b, c, s)
        brx, bry = _rot_local_to_world(rlx_b, rly_b, c, s)
        nx = np.where(box, bx, nx)
        ny = np.where(box, by, ny)
        rx = np.where(box, brx, rx)
        ry = np.where(box, bry, ry)
    vpx = vx - w * ry
    vpy = vy + w * rx
    vrx = vpx - fvx
    vry = vpy - fvy
    vn = vrx * nx + vry * ny
    k = float(phys["contact_k_n_per_m"])
    kd = float(phys["contact_kd_n_s_per_m"])
    fn = np.where(pen > 0.0, k * pen + kd * np.maximum(-vn, 0.0), 0.0)
    fn = np.minimum(fn, float(phys["contact_force_cap_n"]))
    tx = -ny
    ty = nx
    vt = vrx * tx + vry * ty
    kf = float(phys["tangential_k_n_s_per_m"])
    mu = batch["mu"]
    ft = np.clip(-kf * vt, -mu * fn, mu * fn)
    force_x = fn * nx + ft * tx
    force_y = fn * ny + ft * ty
    torque = rx * force_y - ry * force_x
    return force_x, force_y, torque, pen, nx, ny


def simulate_batch(batch: dict[str, np.ndarray], cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    phys = cfg["physics"]
    scene = cfg["scene"]
    dt = float(phys["substep_s"])
    every = int(phys["record_every"])
    n_frames = int(scene["n_frames"])
    n = batch["mass"].shape[0]
    n_sub = (n_frames - 1) * every
    times_sub = np.arange(n_sub + 1, dtype=np.float64) * dt
    grip = gripper_trajectory(batch, times_sub, cfg)
    x = batch["init_x"].copy()
    y = batch["init_y"].copy()
    th = batch["init_th"].copy()
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    mass = batch["mass"]
    inertia = np.where(
        batch["shape"] > 0.5,
        0.5 * mass * batch["radius"] ** 2,
        mass * (batch["hx"] ** 2 + batch["hy"] ** 2) / 3.0,
    )
    inertia = np.maximum(inertia, 1e-8)
    frames_x = np.zeros((n, n_frames))
    frames_y = np.zeros((n, n_frames))
    frames_th = np.zeros((n, n_frames))
    frames_vx = np.zeros((n, n_frames))
    frames_vy = np.zeros((n, n_frames))
    frames_w = np.zeros((n, n_frames))
    frames_hold = np.zeros((n, n_frames))
    frames_g = np.zeros((n, n_frames, 4))
    g = float(phys["g_m_s2"])
    table_mu = float(phys["table_mu"])
    ang_damp = float(phys["angular_damp_per_s"])
    align_max = float(phys["hold_align_rad"])
    pen_min = float(phys["hold_pen_min_m"])
    pen_max = float(phys["hold_pen_max_m"])
    center_max = float(phys["hold_center_max_m"])
    oppose_max = float(phys["hold_normal_dot_max"])

    def store(frame: int, hold: np.ndarray) -> None:
        frames_x[:, frame] = x
        frames_y[:, frame] = y
        frames_th[:, frame] = th
        frames_vx[:, frame] = vx
        frames_vy[:, frame] = vy
        frames_w[:, frame] = w
        frames_hold[:, frame] = hold
        idx = min(frame * every, n_sub)
        frames_g[:, frame, 0] = grip["gx"][:, idx]
        frames_g[:, frame, 1] = grip["gy"][:, idx]
        frames_g[:, frame, 2] = grip["psi"][:, idx]
        frames_g[:, frame, 3] = grip["opening"][:, idx]

    store(0, np.zeros(n))
    rf = float(phys["finger_radius_m"])
    for step in range(n_sub):
        gx = grip["gx"][:, step]
        gy = grip["gy"][:, step]
        psi = grip["psi"][:, step]
        opening = grip["opening"][:, step]
        gx2 = grip["gx"][:, step + 1]
        gy2 = grip["gy"][:, step + 1]
        psi2 = grip["psi"][:, step + 1]
        open2 = grip["opening"][:, step + 1]
        cpsi = np.cos(psi)
        spsi = np.sin(psi)
        half = 0.5 * opening
        lat_x = -spsi
        lat_y = cpsi
        f1x = gx + lat_x * half
        f1y = gy + lat_y * half
        f2x = gx - lat_x * half
        f2y = gy - lat_y * half
        cpsi2 = np.cos(psi2)
        spsi2 = np.sin(psi2)
        half2 = 0.5 * open2
        lat2x = -spsi2
        lat2y = cpsi2
        f1vx = ((gx2 + lat2x * half2) - f1x) / dt
        f1vy = ((gy2 + lat2y * half2) - f1y) / dt
        f2vx = ((gx2 - lat2x * half2) - f2x) / dt
        f2vy = ((gy2 - lat2y * half2) - f2y) / dt
        a1x, a1y, t1, pen1, n1x, n1y = _finger_force(x, y, th, vx, vy, w, f1x, f1y, f1vx, f1vy, batch, cfg)
        a2x, a2y, t2, pen2, n2x, n2y = _finger_force(x, y, th, vx, vy, w, f2x, f2y, f2vx, f2vy, batch, cfg)
        fx = a1x + a2x
        fy = a1y + a2y
        torque = t1 + t2
        vx = vx + (fx / mass) * dt
        vy = vy + (fy / mass) * dt
        w = w + (torque / inertia) * dt
        speed = np.hypot(vx, vy)
        drop = np.minimum(speed, table_mu * g * dt)
        slow = speed > 1e-8
        vx = np.where(slow, vx - drop * vx / np.maximum(speed, 1e-8), 0.0)
        vy = np.where(slow, vy - drop * vy / np.maximum(speed, 1e-8), 0.0)
        w = w * max(0.0, 1.0 - ang_damp * dt)
        x = x + vx * dt
        y = y + vy * dt
        th = wrap(th + w * dt)
        # Holding: opposing outside contacts, object centred, wrist aligned on boxes.
        dot = n1x * n2x + n1y * n2y
        along = (x - gx2) * cpsi2 + (y - gy2) * spsi2
        lat = (x - gx2) * lat2x + (y - gy2) * lat2y
        aligned = np.abs(wrap(th - psi2)) <= align_max
        aligned = np.where(batch["shape"] > 0.5, np.ones_like(aligned), aligned)
        both = (pen1 >= pen_min) & (pen2 >= pen_min) & (pen1 <= pen_max) & (pen2 <= pen_max)
        centred = (np.abs(along) <= center_max) & (np.abs(lat) <= center_max)
        opposing = dot <= oppose_max
        # The commanded opening has to be a pinch, not a shut bumper or a wide miss.
        half_ext = np.where(batch["shape"] > 0.5, batch["radius"], batch["hy"])
        pinch_hi = 2.0 * half_ext + 2.0 * rf
        pinch_lo = 2.0 * half_ext + 2.0 * rf - 2.0 * float(phys["pinch_overlap_m"]) - 0.004
        snug = (open2 <= pinch_hi) & (open2 >= pinch_lo)
        hold = both & centred & opposing & aligned & snug
        vgx = (gx2 - gx) / dt
        vgy = (gy2 - gy) / dt
        vpsi = wrap(psi2 - psi) / dt
        x = np.where(hold, gx2, x)
        y = np.where(hold, gy2, y)
        th = np.where(hold, np.where(batch["shape"] > 0.5, th, psi2), th)
        vx = np.where(hold, vgx, vx)
        vy = np.where(hold, vgy, vy)
        w = np.where(hold, vpsi, w)
        if (step + 1) % every == 0:
            frame = (step + 1) // every
            store(frame, hold.astype(np.float64))
    return {
        "x": frames_x,
        "y": frames_y,
        "th": frames_th,
        "vx": frames_vx,
        "vy": frames_vy,
        "w": frames_w,
        "hold": frames_hold,
        "gripper": frames_g,
        "time": np.arange(n_frames, dtype=np.float64) * dt * every,
    }


def label_rollouts(sim: dict[str, np.ndarray], cfg: dict[str, Any]) -> np.ndarray:
    """0 hold, 1 push, 2 slip, 3 miss. Definitions are in config.yaml."""
    lab = cfg["labels"]
    x = sim["x"]
    y = sim["y"]
    th = sim["th"]
    hold = sim["hold"]
    times = sim["time"]
    disp = np.hypot(x[:, -1] - x[:, 0], y[:, -1] - y[:, 0])
    yaw = np.abs(wrap(th[:, -1] - th[:, 0]))
    transport = times >= float(lab["transport_time_s"])
    if not np.any(transport):
        transport[-1] = True
    hold_frac = hold[:, transport].mean(axis=1)
    names = np.full(x.shape[0], 3, dtype=np.int64)  # miss
    push = disp >= float(lab["push_disp_min_m"])
    slip = (yaw >= float(lab["slip_yaw_min_rad"])) & (disp >= float(lab["slip_disp_min_m"]))
    held = (hold_frac >= float(lab["hold_fraction_min"])) & (disp >= float(lab["hold_disp_min_m"]))
    names[push] = 1
    names[slip] = 2
    names[held] = 0
    return names


LABEL_NAME = {0: "hold", 1: "push", 2: "slip", 3: "miss"}


def roll_until(
    rng: np.random.Generator,
    kind: str,
    pool: list[dict[str, float]],
    need: int,
    want: set[str],
    cfg: dict[str, Any],
    scale: float = 1.0,
    batch: int = 64,
    max_batches: int = 40,
) -> dict[str, Any]:
    """Keep simulating until `need` episodes carry a wanted label."""
    kept: list[dict[str, np.ndarray]] = []
    got = 0
    seen = 0
    counts = {name: 0 for name in LABEL_NAME.values()}
    for _ in range(max_batches):
        if got >= need:
            break
        spec = make_batch(rng, kind, pool, batch, cfg, scale=scale)
        sim = simulate_batch(spec, cfg)
        labels = label_rollouts(sim, cfg)
        for code, name in LABEL_NAME.items():
            counts[name] += int(np.sum(labels == code))
        seen += batch
        take = np.array([LABEL_NAME[int(code)] in want for code in labels], dtype=bool)
        if not np.any(take):
            continue
        piece = {
            "x": sim["x"][take],
            "y": sim["y"][take],
            "th": sim["th"][take],
            "vx": sim["vx"][take],
            "vy": sim["vy"][take],
            "w": sim["w"][take],
            "hold": sim["hold"][take],
            "gripper": sim["gripper"][take],
            "label": labels[take],
            "mass": spec["mass"][take],
            "hx": spec["hx"][take],
            "hy": spec["hy"][take],
            "mu": spec["mu"][take],
            "shape": spec["shape"][take],
            "kind": spec["kind"][take],
            "pos_off": spec["pos_off"][take],
            "yaw_off": spec["yaw_off"][take],
        }
        kept.append(piece)
        got += int(take.sum())
    if got < need:
        raise RuntimeError(
            f"{kind} produced {got}/{need} episodes in {want} after {seen} tries. counts={counts}"
        )
    merged = {key: np.concatenate([piece[key] for piece in kept], axis=0)[:need] for key in kept[0]}
    merged["time"] = sim["time"]
    merged["yield_counts"] = counts
    merged["seen"] = seen
    return merged


def probe_yields(cfg: dict[str, Any], seed: int = 0, n: int = 80) -> dict[str, dict[str, int]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    pool = _object_table(cfg, "seen")
    out: dict[str, dict[str, int]] = {}
    for kind in KINDS:
        spec = make_batch(rng, kind, pool, n, cfg, scale=1.0)
        sim = simulate_batch(spec, cfg)
        labels = label_rollouts(sim, cfg)
        counts = {name: int(np.sum(labels == code)) for code, name in LABEL_NAME.items()}
        disp = np.hypot(sim["x"][:, -1] - sim["x"][:, 0], sim["y"][:, -1] - sim["y"][:, 0])
        yaw = np.abs(wrap(sim["th"][:, -1] - sim["th"][:, 0]))
        counts["disp_median_m"] = float(np.median(disp))
        counts["yaw_median_rad"] = float(np.median(yaw))
        out[kind] = counts
    return out
