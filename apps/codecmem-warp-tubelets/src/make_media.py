"""Still and a short clip of one seed-0 horizontal scroll."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_tubelets"
ART = APP / "artifacts"

SCALE_COLOR = {
    8: np.asarray([0.15, 0.72, 0.38], dtype=np.float32),
    16: np.asarray([0.92, 0.55, 0.08], dtype=np.float32),
    32: np.asarray([0.20, 0.38, 0.86], dtype=np.float32),
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "figure.dpi": 120,
            "savefig.dpi": 200,
        }
    )


def _token_map(frame: np.ndarray, boxes: list[dict[str, int]]) -> np.ndarray:
    vis = (0.28 * frame).astype(np.float32)
    for box in boxes:
        y, x, scale = int(box["y"]), int(box["x"]), int(box["s"])
        color = SCALE_COLOR.get(scale, SCALE_COLOR[8])
        vis[y : y + scale, x : x + scale] = 0.45 * vis[y : y + scale, x : x + scale] + 0.55 * color
        vis[y : y + 1, x : x + scale] = color
        vis[y + scale - 1 : y + scale, x : x + scale] = color
        vis[y : y + scale, x : x + 1] = color
        vis[y : y + scale, x + scale - 1 : x + scale] = color
    return np.clip(vis, 0.0, 1.0)


def _error(gt: np.ndarray, recon: np.ndarray) -> np.ndarray:
    mag = np.clip(np.mean(np.abs(gt - recon), axis=-1) * 8.0, 0.0, 1.0)
    return np.repeat(mag[..., None], 3, axis=-1)


def _panel(gt: np.ndarray, recon: np.ndarray, boxes: list[list[dict[str, int]]], status: str) -> None:
    _style()
    times = [0, 16, 32, gt.shape[0] - 1]
    columns = ("Ground truth", "Codec recon", "|error| × 8", "Stored tubelets")
    fig, axes = plt.subplots(len(times), 4, figsize=(7.2, 7.4))
    for r, t in enumerate(times):
        images = (gt[t], recon[t], _error(gt[t], recon[t]), _token_map(gt[t], boxes[t]))
        for c, image in enumerate(images):
            ax = axes[r, c]
            ax.imshow(np.clip(image, 0, 1), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(columns[c])
            if c == 0:
                ax.set_ylabel(f"t = {t}", fontweight="bold")
    fig.suptitle(status, fontsize=11, fontweight="bold")
    fig.tight_layout()
    ART.mkdir(parents=True, exist_ok=True)
    fig.savefig(ART / "codecmem-warp-tubelets.png", bbox_inches="tight")
    plt.close(fig)


def _font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _video(gt: np.ndarray, recon: np.ndarray, uniform: np.ndarray, boxes: list[list[dict[str, int]]]) -> None:
    scale = 4
    header = 28
    height, width = gt.shape[1], gt.shape[2]
    canvas_w = width * scale * 4
    canvas_h = header + height * scale
    if canvas_w % 2:
        canvas_w += 1
    if canvas_h % 2:
        canvas_h += 1
    font = _font(14)
    frame_dir = ART / "_frames"
    if frame_dir.exists():
        shutil.rmtree(frame_dir)
    frame_dir.mkdir(parents=True)
    for t in range(gt.shape[0]):
        strips = (
            gt[t],
            recon[t],
            uniform[t],
            _token_map(gt[t], boxes[t]),
        )
        sheet = Image.new("RGB", (canvas_w, canvas_h), (12, 16, 20))
        draw = ImageDraw.Draw(sheet)
        for i, label in enumerate(("GT", "codec", "uniform", "tubelets")):
            draw.text((i * width * scale + 8, 6), label, fill=(240, 240, 240), font=font)
        for i, image in enumerate(strips):
            tile = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8), mode="RGB")
            tile = tile.resize((width * scale, height * scale), Image.Resampling.NEAREST)
            sheet.paste(tile, (i * width * scale, header))
        sheet.save(frame_dir / f"frame_{t:03d}.png")
    if shutil.which("ffmpeg") is None:
        note = ART / "media_backend.txt"
        note.write_text("ffmpeg was not found. The PNG still was written. The MP4 and GIF were not.\n")
        shutil.rmtree(frame_dir)
        print("ffmpeg not found; skipped MP4 and GIF")
        return
    dest = ART / "codecmem-warp-tubelets.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "8",
            "-i",
            str(frame_dir / "frame_%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(dest),
        ],
        check=True,
    )
    gif = ART / "codecmem-warp-tubelets.gif"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "8",
            "-i",
            str(frame_dir / "frame_%03d.png"),
            "-vf",
            "scale=640:-2:flags=neighbor",
            "-loop",
            "0",
            str(gif),
        ],
        check=True,
    )
    shutil.rmtree(frame_dir)


def main() -> None:
    data = np.load(EXP / "preview.npz")
    meta = json.loads((EXP / "preview_boxes.json").read_text())
    status_path = EXP / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        title = (
            f"{status['status']}  ·  codec PSNR {status['summary']['codec_psnr']['mean']:.1f} dB"
            f"  ·  tokens {status['summary']['ratio']['mean'] * 100:.1f}% of dense"
        )
    else:
        title = f"codec PSNR {meta['psnr']:.1f} dB"
    _panel(data["gt"], data["recon"], meta["boxes"], title)
    _video(data["gt"], data["recon"], data["uniform"], meta["boxes"])
    print("wrote", ART / "codecmem-warp-tubelets.png")


if __name__ == "__main__":
    main()
