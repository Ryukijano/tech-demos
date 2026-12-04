"""Still, MP4 and GIF for the seed-0 translate clip."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from synth import COLORS, make_clip

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_readout"
ART = APP / "artifacts"


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_tracks(
    frame: np.ndarray,
    tracks: np.ndarray,
    visible: np.ndarray,
    time: int,
    rings: bool,
) -> Image.Image:
    image = Image.fromarray(frame, mode="RGB")
    draw = ImageDraw.Draw(image)
    n_points = tracks.shape[0]
    for index in range(n_points):
        color = tuple(int(channel) for channel in COLORS[index])
        start = max(0, time - 8)
        trail = [(float(tracks[index, t, 0]), float(tracks[index, t, 1])) for t in range(start, time + 1)]
        if len(trail) >= 2:
            draw.line(trail, fill=color, width=2)
        x, y = float(tracks[index, time, 0]), float(tracks[index, time, 1])
        radius = 5 if rings else 4
        box = (x - radius, y - radius, x + radius, y + radius)
        shown = bool(visible[index, time])
        if rings:
            draw.ellipse(box, outline=(255, 220, 40), width=2)
        elif shown:
            draw.ellipse(box, fill=color, outline=(255, 255, 255))
        else:
            draw.ellipse(box, outline=color, width=2)
    return image


def _sheet(frames: list[Image.Image], labels: tuple[str, str, str], scale: int) -> Image.Image:
    width, height = frames[0].size
    header = 28
    canvas = Image.new("RGB", (width * scale * 3, header + height * scale), (12, 16, 20))
    draw = ImageDraw.Draw(canvas)
    font = _font(16)
    for index, label in enumerate(labels):
        draw.text((index * width * scale + 8, 4), label, fill=(240, 240, 240), font=font)
        tile = frames[index].resize((width * scale, height * scale), Image.Resampling.NEAREST)
        canvas.paste(tile, (index * width * scale, header))
    return canvas


def _panels(video: np.ndarray, gt: np.ndarray, pred: np.ndarray, pred_vis: np.ndarray, argmax: np.ndarray, title: str) -> None:
    matplotlib.rcParams.update(
        {"font.family": "serif", "axes.titlesize": 10, "axes.titleweight": "bold", "savefig.dpi": 200}
    )
    times = (0, 5, 10, video.shape[0] - 1)
    fig, axes = plt.subplots(len(times), 3, figsize=(7.2, 8.2))
    columns = ("Ground truth", "Readout 5×5", "Argmax 1×1")
    for row, time in enumerate(times):
        images = (
            _draw_tracks(video[time], gt, np.ones(gt.shape[:2], dtype=bool), time, True),
            _draw_tracks(video[time], pred, pred_vis, time, False),
            _draw_tracks(video[time], argmax, pred_vis, time, False),
        )
        for col, image in enumerate(images):
            ax = axes[row, col]
            ax.imshow(np.asarray(image), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col])
            if col == 0:
                ax.set_ylabel(f"t = {time}", fontweight="bold")
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    ART.mkdir(parents=True, exist_ok=True)
    fig.savefig(ART / "frozen-dit-tracks.png", bbox_inches="tight")
    plt.close(fig)


def _encode(frame_dir: Path) -> None:
    if shutil.which("ffmpeg") is None:
        (ART / "media_backend.txt").write_text(
            "ffmpeg was not found. The PNG still was written. The MP4 and GIF were not.\n",
            encoding="utf-8",
        )
        print("ffmpeg not found; skipped MP4 and GIF")
        return
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", "4",
            "-i", str(frame_dir / "frame_%03d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            str(ART / "frozen-dit-tracks.mp4"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", "4",
            "-i", str(frame_dir / "frame_%03d.png"),
            "-vf", "fps=4,scale=960:-2:flags=neighbor,split[s0][s1];[s0]palettegen=max_colors=64[p];[s1][p]paletteuse",
            "-loop", "0",
            str(ART / "frozen-dit-tracks.gif"),
        ],
        check=True,
    )


def main() -> None:
    cfg = yaml.safe_load((EXP / "config.yaml").read_text(encoding="utf-8"))
    raw = json.loads((EXP / "raw.json").read_text(encoding="utf-8"))
    preview = raw["preview"]
    clip = make_clip(
        0,
        "translate",
        frames=int(cfg["geometry"]["frames"]),
        n_points=int(cfg["geometry"]["points"]),
        radius=float(cfg["standin"]["paint_radius"]),
        pool_sigma=float(cfg["standin"]["pool_sigma"]),
    )
    video = clip["video"]
    gt = np.asarray(clip["tracks"], dtype=np.float32)
    pred = np.asarray(preview["tracks"], dtype=np.float32)
    queries = np.asarray(clip["queries"], dtype=np.float32)
    for index in range(queries.shape[0]):
        frame = int(queries[index, 0])
        if abs(float(pred[index, frame, 0]) - float(queries[index, 2])) > 0.05:
            raise SystemExit("preview tracks do not match the regenerated clip")
        if abs(float(pred[index, frame, 1]) - float(queries[index, 1])) > 0.05:
            raise SystemExit("preview tracks do not match the regenerated clip")
    argmax = np.asarray(preview["argmax_tracks"], dtype=np.float32)
    visible = np.asarray(preview["visible"], dtype=bool)
    status_path = EXP / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        mean_delta = status["summary"]["readout_delta"]["mean"]
        title = f"{status['status']}  ·  stand-in δ {mean_delta:.1f}  ·  not a DiT"
    else:
        title = "stand-in readout"
    _panels(video, gt, pred, visible, argmax, title)
    frame_dir = ART / "_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True)
    labels = ("GT", "readout", "argmax")
    for time in range(video.shape[0]):
        panels = (
            _draw_tracks(video[time], gt, np.ones(gt.shape[:2], dtype=bool), time, True),
            _draw_tracks(video[time], pred, visible, time, False),
            _draw_tracks(video[time], argmax, visible, time, False),
        )
        _sheet(list(panels), labels, scale=2).save(frame_dir / f"frame_{time:03d}.png")
    _encode(frame_dir)
    shutil.rmtree(frame_dir, ignore_errors=True)
    print("wrote", ART / "frozen-dit-tracks.png")


if __name__ == "__main__":
    main()
