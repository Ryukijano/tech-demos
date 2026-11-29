"""Still and a short clip of four grasp outcomes with both predictors.

Matplotlib draws the planar scene. ffmpeg writes the MP4. Pillow writes a
GIF if ffmpeg is missing. The frames come from the seed-0 showcase stored
in raw.json, so this does not resimulate.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, Polygon, Rectangle

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_grasp"
ART = APP / "artifacts"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Liberation Serif"],
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "font.size": 11,
    }
)

BLUE = "#0072B2"
GREEN = "#009E73"
CLAY = "#C65D3B"
FINGER = "#2F3E46"
GT = "#1A1A1A"


def _status_line() -> str:
    path = EXP / "status.json"
    if not path.exists():
        return "Failure-data grasp analogue"
    status = json.loads(path.read_text())
    return (
        f"Status {status['status']}  ·  success vs static gap {status['success_vs_static_gap']:.0%}"
        f"  ·  mix vs success {status['reduction_failures']:.0%} seen, {status['reduction_unseen']:.0%} unseen"
    )


def _object_patch(x: float, y: float, th: float, hx: float, hy: float, shape: float) -> Any:
    if shape > 0.5:
        return Circle((x, y), hx, facecolor=CLAY, edgecolor="#3D1F16", linewidth=1.0, alpha=0.95, zorder=3)
    corners = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, -s], [s, c]])
    world = corners @ rot.T + np.array([x, y])
    return Polygon(world, closed=True, facecolor=CLAY, edgecolor="#3D1F16", linewidth=1.0, zorder=3)


def _fingers(gx: float, gy: float, psi: float, opening: float, rf: float) -> tuple[np.ndarray, np.ndarray]:
    lat_x, lat_y = -np.sin(psi), np.cos(psi)
    half = 0.5 * opening
    f1 = np.array([gx + lat_x * half, gy + lat_y * half])
    f2 = np.array([gx - lat_x * half, gy - lat_y * half])
    return f1, f2


def _draw_panel(ax: plt.Axes, episode: dict[str, Any], frame: int, rf: float, title: str) -> None:
    x = np.asarray(episode["x"], dtype=float)
    y = np.asarray(episode["y"], dtype=float)
    th = np.asarray(episode["th"], dtype=float)
    grip = np.asarray(episode["gripper"], dtype=float)
    hx = float(episode["hx"])
    hy = float(episode["hy"])
    pred_s = np.asarray(episode["pred"]["success"], dtype=float)
    pred_m = np.asarray(episode["pred"]["mixed"], dtype=float)
    ax.set_aspect("equal")
    ax.set_xlim(-0.22, 0.28)
    ax.set_ylim(-0.18, 0.20)
    ax.add_patch(Rectangle((-0.24, -0.20), 0.56, 0.42, facecolor="#F4F1EA", edgecolor="none", zorder=0))
    # Predictions are for frames 1..H. Draw them under the recorded path.
    if frame >= 1:
        end = min(frame, pred_s.shape[0])
        ax.plot(pred_s[:end, 0], pred_s[:end, 1], color=BLUE, linewidth=2.0, linestyle="--", label="Success-only", zorder=2)
        ax.plot(pred_m[:end, 0], pred_m[:end, 1], color=GREEN, linewidth=2.0, linestyle="-", label="Success+failure", zorder=2)
    ax.plot(x[: frame + 1], y[: frame + 1], color="white", linewidth=4.2, solid_capstyle="round", zorder=4)
    ax.plot(x[: frame + 1], y[: frame + 1], color=GT, linewidth=2.2, solid_capstyle="round", label="Recorded", zorder=5)
    ax.add_patch(_object_patch(x[frame], y[frame], th[frame], hx, hy, float(episode["shape"])))
    f1, f2 = _fingers(grip[frame, 0], grip[frame, 1], grip[frame, 2], grip[frame, 3], rf)
    for finger in (f1, f2):
        ax.add_patch(Circle(finger, rf, facecolor=FINGER, edgecolor="none", zorder=4))
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#D9D3C7")


def _titles() -> dict[str, str]:
    return {
        "hold": "Successful hold",
        "push": "Off-centre push",
        "slip": "Rotated slip",
        "early": "Early close",
    }


def _figure(episodes: dict[str, Any], frame: int, rf: float, status: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6), constrained_layout=True)
    order = [key for key in ("hold", "push", "slip", "early") if key in episodes]
    for ax, key in zip(axes.ravel(), order):
        _draw_panel(ax, episodes[key], frame, rf, _titles()[key])
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.suptitle(status, fontweight="bold", fontsize=12, y=1.08)
    return fig


def _ffmpeg(frame_dir: Path, dest: Path, fps: int) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-crf",
            "20",
            str(dest),
        ],
        check=True,
    )


def _gif(paths: list[Path], dest: Path, fps: int) -> None:
    from PIL import Image

    frames = [Image.open(path).convert("RGB") for path in paths]
    frames[0].save(
        dest,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
    )


def main() -> None:
    ART.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    raw = json.loads((EXP / "raw.json").read_text())
    showcase = None
    for payload in raw["per_seed"].values():
        if payload.get("showcase"):
            showcase = payload["showcase"]
            break
    if not showcase:
        raise RuntimeError("raw.json has no showcase rollouts")
    rf = float(cfg["physics"]["finger_radius_m"])
    status = _status_line()
    # Still at the frame where the recorded object has moved, inside the scored horizon.
    frame = 14
    fig = _figure(showcase, frame, rf, status)
    png = ART / "worldreforge-failure-physics.png"
    fig.savefig(png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    n_frames = len(next(iter(showcase.values()))["x"])
    fps = 8
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        paths: list[Path] = []
        # Play the grasp twice so the clip is long enough to read.
        index = 0
        for _repeat in range(2):
            for frame_i in range(n_frames):
                fig = _figure(showcase, frame_i, rf, status)
                path = folder / f"frame_{index:03d}.png"
                fig.savefig(path, bbox_inches="tight", facecolor="white")
                plt.close(fig)
                paths.append(path)
                index += 1
        mp4 = ART / "worldreforge-failure-physics.mp4"
        gif = ART / "worldreforge-failure-physics.gif"
        try:
            _ffmpeg(folder, mp4, fps)
            backend = "matplotlib+ffmpeg"
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            backend = f"ffmpeg failed ({exc}); gif only"
        _gif(paths, gif, fps)
    (ART / "media_backend.txt").write_text(backend + "\n")
    print(f"wrote {png.name} and video via {backend}")


if __name__ == "__main__":
    main()
