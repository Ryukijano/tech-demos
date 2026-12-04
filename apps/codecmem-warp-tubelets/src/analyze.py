"""Tables, status, and the rate plot. Thresholds are read from config.yaml."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

APP = Path(__file__).resolve().parents[1]
EXP = APP / "experiments" / "exp1_cpu_tubelets"

METHODS = ("dense", "uniform", "nowarp", "codec")
COLORS = {
    "dense": "#4C4C4C",
    "uniform": "#0072B2",
    "nowarp": "#E69F00",
    "codec": "#009E73",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _bold_legend(ax: plt.Axes, **kwargs: Any) -> None:
    legend = ax.legend(**kwargs)
    if legend is None:
        return
    for text in legend.get_texts():
        text.set_fontweight("bold")


def _mean_std(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return float(arr.mean()) if arr.size else float("nan"), 0.0
    return float(arr.mean()), float(arr.std(ddof=1))


def _seed_metrics(clips: list[dict[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for method in METHODS:
        psnrs = [float(c[method]["psnr"]) for c in clips]
        probes = [float(c[method]["probe_rmse"]) for c in clips]
        out[f"{method}_psnr"] = float(np.mean(psnrs))
        out[f"{method}_probe"] = float(np.mean(probes))
    tokens = sum(float(c["codec"]["tokens"]) for c in clips)
    dense = sum(float(c["dense"]["tokens"]) for c in clips)
    out["ratio"] = tokens / dense
    fps = [float(c["fps"]) for c in clips]
    out["fps"] = float(np.mean(fps))
    return out


def _decide(summary: dict[str, float], thresholds: dict[str, Any]) -> dict[str, Any]:
    partial = thresholds["partial"]
    checks = [
        ("psnr_min_db", summary["codec_psnr"] >= float(thresholds["psnr_min_db"]), summary["codec_psnr"], float(thresholds["psnr_min_db"])),
        ("token_ratio_max", summary["ratio"] <= float(thresholds["token_ratio_max"]), summary["ratio"], float(thresholds["token_ratio_max"])),
        (
            "psnr_margin_vs_uniform_db",
            summary["codec_psnr"] - summary["uniform_psnr"] >= float(thresholds["psnr_margin_vs_uniform_db"]),
            summary["codec_psnr"] - summary["uniform_psnr"],
            float(thresholds["psnr_margin_vs_uniform_db"]),
        ),
        (
            "psnr_margin_vs_nowarp_db",
            summary["codec_psnr"] - summary["nowarp_psnr"] >= float(thresholds["psnr_margin_vs_nowarp_db"]),
            summary["codec_psnr"] - summary["nowarp_psnr"],
            float(thresholds["psnr_margin_vs_nowarp_db"]),
        ),
        (
            "probe_rmse_max_px",
            summary["codec_probe"] <= float(thresholds["probe_rmse_max_px"]),
            summary["codec_probe"],
            float(thresholds["probe_rmse_max_px"]),
        ),
        (
            "probe_not_worse_than_uniform",
            summary["codec_probe"] <= summary["uniform_probe"],
            summary["codec_probe"] - summary["uniform_probe"],
            0.0,
        ),
        (
            "dense_probe_rmse_max_px",
            summary["dense_probe"] <= float(thresholds["dense_probe_rmse_max_px"]),
            summary["dense_probe"],
            float(thresholds["dense_probe_rmse_max_px"]),
        ),
    ]
    primary = all(ok for _, ok, _, _ in checks)
    partial_ok = (
        summary["codec_psnr"] >= float(partial["psnr_min_db"])
        and summary["ratio"] <= float(partial["token_ratio_max"])
        and summary["codec_probe"] <= summary["uniform_probe"] + float(partial["probe_rmse_slack_vs_uniform_px"])
        and summary["codec_psnr"] >= summary["nowarp_psnr"]
    )
    if primary:
        status = "PASS"
    elif partial_ok:
        status = "PARTIAL"
    else:
        status = "FAIL"
    return {
        "status": status,
        "checks": [
            {"name": name, "met": bool(ok), "value": float(value), "bar": float(bar)}
            for name, ok, value, bar in checks
        ],
    }


def _fmt(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _plot(raw: dict[str, Any], seed_rows: list[dict[str, float]]) -> None:
    _style()
    ks = raw["seeds"][0]["clips"][0]["sweep"]
    k_values = [int(row["k"]) for row in ks]
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.15))
    ax = axes[0]
    for method, key in (("codec", "codec_psnr"), ("nowarp", "nowarp_psnr"), ("uniform", "uniform_psnr")):
        means = []
        stds = []
        xs = []
        xstd = []
        for k in k_values:
            psnrs = []
            ratios = []
            for seed in raw["seeds"]:
                clip_p = []
                clip_r = []
                for clip in seed["clips"]:
                    match = next(row for row in clip["sweep"] if int(row["k"]) == k)
                    clip_p.append(float(match[key]))
                    clip_r.append(float(match["ratio"]))
                psnrs.append(float(np.mean(clip_p)))
                ratios.append(float(np.mean(clip_r)))
            m, s = _mean_std(psnrs)
            xm, xs_ = _mean_std(ratios)
            means.append(m)
            stds.append(s)
            xs.append(xm)
            xstd.append(xs_)
        ax.errorbar(
            xs,
            means,
            yerr=stds,
            xerr=xstd,
            color=COLORS[method],
            marker="o",
            linewidth=1.6,
            markersize=4.5,
            capsize=2,
            label=method,
        )
    op_x = [row["ratio"] for row in seed_rows]
    op_y = [row["codec_psnr"] for row in seed_rows]
    star_x = float(np.mean(op_x))
    star_y = float(np.mean(op_y))
    ax.errorbar(
        [star_x],
        [star_y],
        xerr=[float(np.std(op_x, ddof=1))],
        yerr=[float(np.std(op_y, ddof=1))],
        fmt="*",
        color="#111111",
        markersize=14,
        markeredgecolor=COLORS["codec"],
        markeredgewidth=0.8,
        capsize=2,
        label="codec, γ = 28 dB",
        zorder=6,
    )
    ax.annotate(
        "γ = 28 dB",
        xy=(star_x, star_y),
        xytext=(star_x - 0.018, star_y + 12),
        fontsize=8,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "linewidth": 0.6},
    )
    ax.axhline(28.0, color="#666666", linestyle="--", linewidth=0.8, label="28 dB bar")
    ax.set_xlabel("Tokens / dense tokens")
    ax.set_ylabel("Reconstruction PSNR (dB)")
    ax.set_title("Equal-budget rate curve")
    _bold_legend(ax, fontsize=7, frameon=False, loc="upper left")
    ax.set_ylim(0, 105)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    ax = axes[1]
    labels = ["Dense", "Uniform", "No warp", "Codec"]
    keys = ["dense_probe", "uniform_probe", "nowarp_probe", "codec_probe"]
    colors = [COLORS["dense"], COLORS["uniform"], COLORS["nowarp"], COLORS["codec"]]
    means = []
    stds = []
    for key in keys:
        m, s = _mean_std([row[key] for row in seed_rows])
        means.append(m)
        stds.append(s)
    xpos = np.arange(len(labels))
    ax.bar(xpos, means, yerr=stds, color=colors, width=0.72, capsize=3, edgecolor="black", linewidth=0.4)
    ax.axhline(4.0, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Sprite RMSE (px)")
    ax.set_title("Position from stored tokens")
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.5)
    fig.tight_layout()
    fig.savefig(EXP / "plot.png", bbox_inches="tight")
    fig.savefig(EXP / "plot.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw = json.loads((EXP / "raw.json").read_text())
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    thresholds = raw.get("thresholds") or cfg["thresholds"]
    seed_rows = [_seed_metrics(seed["clips"]) for seed in raw["seeds"]]
    summary = {}
    for key in seed_rows[0]:
        summary[key] = _mean_std([row[key] for row in seed_rows])
    decision = _decide({key: summary[key][0] for key in summary}, thresholds)
    status = {
        "status": decision["status"],
        "checks": decision["checks"],
        "summary": {key: {"mean": summary[key][0], "std": summary[key][1]} for key in summary},
        "per_seed": seed_rows,
        "wall_s": raw["wall_s"],
        "k_max": raw["k_max"],
        "psnr_cap_db": cfg["geometry"]["psnr_cap_db"],
    }
    (EXP / "status.json").write_text(json.dumps(status, indent=2) + "\n")

    lines = [
        "# CodecMem warp-tubelet results",
        "",
        f"Status: **{decision['status']}**. Seed mean ± sample std (n = 3).",
        "",
        "| Method | PSNR (dB) | Probe RMSE (px) |",
        "|---|---:|---:|",
    ]
    for method in METHODS:
        lines.append(
            f"| {method} | {_fmt(*summary[f'{method}_psnr'])} | {_fmt(*summary[f'{method}_probe'])} |"
        )
    lines += [
        "",
        f"Codec token ratio: {_fmt(*summary['ratio'], 3)}.",
        f"Codec encode rate: {_fmt(*summary['fps'], 1)} frames/s on this CPU, 64×64.",
        "",
        "## Per seed",
        "",
        "| Seed | Codec PSNR | Uniform | No warp | Ratio | Codec RMSE | Uniform RMSE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, row in zip(raw["seeds"], seed_rows):
        lines.append(
            f"| {seed['seed']} | {row['codec_psnr']:.2f} | {row['uniform_psnr']:.2f} | "
            f"{row['nowarp_psnr']:.2f} | {row['ratio']:.3f} | {row['codec_probe']:.2f} | {row['uniform_probe']:.2f} |"
        )
    lines += ["", "## Checks", ""]
    for check in decision["checks"]:
        flag = "met" if check["met"] else "miss"
        lines.append(f"- {check['name']}: {check['value']:.4f} vs {check['bar']:.4f} ({flag})")
    lines += ["", "## Per clip", "", "| Seed | Kind | Codec PSNR | Uniform | No warp | Codec RMSE | Uniform RMSE | No-warp RMSE |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for seed in raw["seeds"]:
        for clip in seed["clips"]:
            lines.append(
                f"| {seed['seed']} | {clip['kind']} | {clip['codec']['psnr']:.2f} | "
                f"{clip['uniform']['psnr']:.2f} | {clip['nowarp']['psnr']:.2f} | "
                f"{clip['codec']['probe_rmse']:.2f} | {clip['uniform']['probe_rmse']:.2f} | "
                f"{clip['nowarp']['probe_rmse']:.2f} |"
            )
    lines.append("")
    (EXP / "results.md").write_text("\n".join(lines))

    with (EXP / "results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["seed", "kind", "method", "psnr_db", "tokens", "probe_rmse_px", "encode_fps"])
        for seed in raw["seeds"]:
            for clip in seed["clips"]:
                for method in METHODS:
                    writer.writerow(
                        [
                            seed["seed"],
                            clip["kind"],
                            method,
                            f"{clip[method]['psnr']:.6f}",
                            f"{clip[method]['tokens']:.1f}",
                            f"{clip[method]['probe_rmse']:.6f}",
                            f"{clip['fps']:.4f}" if method == "codec" else "",
                        ]
                    )

    bp_lines = [
        "# Breakpoints",
        "",
        "Seed 0. Not part of the status. The same γ = 28 dB gate and 12.5% window cap as the main run.",
        "",
        "| Case | Codec PSNR | Ratio | Codec RMSE | Uniform RMSE | No-warp PSNR | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in raw["breakpoints"]:
        bp_lines.append(
            f"| {row['name']} | {row['codec']['psnr']:.2f} | {row['codec']['ratio']:.3f} | "
            f"{row['codec']['probe_rmse']:.2f} | {row['uniform']['probe_rmse']:.2f} | "
            f"{row['nowarp']['psnr']:.2f} | {row['fps']:.1f} |"
        )
    bp_lines.append("")
    (EXP / "breakpoints.md").write_text("\n".join(bp_lines))
    _plot(raw, seed_rows)
    print(decision["status"], _fmt(*summary["codec_psnr"]), "ratio", _fmt(*summary["ratio"], 3))


if __name__ == "__main__":
    main()
