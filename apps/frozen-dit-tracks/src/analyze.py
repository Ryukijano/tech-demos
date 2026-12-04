"""Tables, the pre-registered verdict, and the figure. Bars come from config.yaml."""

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
EXP = APP / "experiments" / "exp1_cpu_readout"

SERIES = (
    ("readout", "Readout 5×5", "#009E73"),
    ("argmax", "Argmax 1×1", "#D55E00"),
    ("rounded", "Rounded to centres", "#0072B2"),
    ("static", "Static copy", "#7A7A7A"),
)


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


def _decide(summary: dict[str, float], thresholds: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    partial = thresholds["partial"]
    gap_argmax = summary["readout_delta"] - summary["argmax_delta"]
    drop_rounded = summary["readout_delta"] - summary["rounded_delta"]
    gap_static = summary["readout_delta"] - summary["static_delta"]
    checks = [
        ("delta_avg_min", summary["readout_delta"] >= float(thresholds["delta_avg_min"]), summary["readout_delta"], float(thresholds["delta_avg_min"])),
        ("delta_gap_vs_argmax", gap_argmax >= float(thresholds["delta_gap_vs_argmax"]), gap_argmax, float(thresholds["delta_gap_vs_argmax"])),
        ("delta_drop_when_rounded", drop_rounded >= float(thresholds["delta_drop_when_rounded"]), drop_rounded, float(thresholds["delta_drop_when_rounded"])),
        ("aj_min", summary["readout_aj"] >= float(thresholds["aj_min"]), summary["readout_aj"], float(thresholds["aj_min"])),
        ("delta_gap_vs_static", gap_static >= float(thresholds["delta_gap_vs_static"]), gap_static, float(thresholds["delta_gap_vs_static"])),
    ]
    passed = all(item[1] for item in checks)
    partial_ok = (
        summary["readout_delta"] >= float(partial["delta_avg_min"])
        and gap_argmax >= float(partial["delta_gap_vs_argmax"])
        and drop_rounded >= float(partial["delta_drop_when_rounded"])
        and summary["readout_aj"] >= float(partial["aj_min"])
        and gap_static >= float(partial["delta_gap_vs_static"])
    )
    if passed:
        status = "PASS"
    elif partial_ok:
        status = "PARTIAL"
    else:
        status = "FAIL"
    packed = [{"name": name, "met": bool(met), "value": float(value), "bar": float(bar)} for name, met, value, bar in checks]
    return status, packed


def _by_kind(rows: list[dict[str, Any]], kinds: list[str], key: str) -> tuple[list[float], list[float]]:
    means, stds = [], []
    for kind in kinds:
        values = [float(row[key]) for row in rows if row["kind"] == kind]
        mean, std = _mean_std(values)
        means.append(mean)
        stds.append(std)
    return means, stds


def _plot(rows: list[dict[str, Any]], kinds: list[str], thresholds: dict[str, Any]) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6))
    x = np.arange(len(kinds))
    width = 0.18
    delta_keys = {
        "readout": "readout_delta",
        "argmax": "argmax_delta",
        "rounded": "rounded_delta",
        "static": "static_delta",
    }
    for index, (key, label, color) in enumerate(SERIES):
        means, stds = _by_kind(rows, kinds, delta_keys[key])
        axes[0].bar(
            x + (index - 1.5) * width,
            means,
            width,
            yerr=stds,
            label=label,
            color=color,
            capsize=2.5,
            error_kw={"elinewidth": 0.8, "ecolor": "black"},
        )
    axes[0].axhline(float(thresholds["delta_avg_min"]), color="0.15", linestyle="--", linewidth=0.8)
    axes[0].set_ylabel(r"$\delta^{x}_{\mathrm{avg}}$")
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x, kinds)
    axes[0].set_xlabel("Motion")
    axes[0].set_title(r"Position accuracy (bar 60)")

    for index, (key, label, color) in enumerate(SERIES[:2]):
        field = "readout_aj" if key == "readout" else "argmax_aj"
        means, stds = _by_kind(rows, kinds, field)
        axes[1].bar(
            x + (index - 0.5) * 0.32,
            means,
            0.32,
            yerr=stds,
            label=label,
            color=color,
            capsize=2.5,
            error_kw={"elinewidth": 0.8, "ecolor": "black"},
        )
    axes[1].axhline(float(thresholds["aj_min"]), color="0.15", linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("Average Jaccard")
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(x, kinds)
    axes[1].set_xlabel("Motion")
    axes[1].set_title("Average Jaccard (bar 40)")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([0], [0], color="0.15", linestyle="--", linewidth=0.9))
    labels.append("Pre-registered bar")
    legend = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=5,
        frameon=False,
        fontsize=8,
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.suptitle("CPU stand-in, TAP-Vid first, seeds 0–2", fontsize=12, fontweight="bold", y=1.14)
    fig.tight_layout()
    fig.savefig(EXP / "plot.png", bbox_inches="tight")
    fig.savefig(EXP / "plot.pdf", bbox_inches="tight")
    plt.close(fig)


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def main() -> None:
    cfg = yaml.safe_load((EXP / "config.yaml").read_text(encoding="utf-8"))
    raw = json.loads((EXP / "raw.json").read_text(encoding="utf-8"))
    if raw["thresholds"] != cfg["thresholds"]:
        raise SystemExit("config.yaml thresholds do not match the thresholds stored with the run")
    rows: list[dict[str, Any]] = raw["clips"]
    kinds = [str(kind) for kind in cfg["eval"]["kinds"]]
    summary_keys = (
        "readout_delta",
        "readout_aj",
        "readout_oa",
        "argmax_delta",
        "argmax_aj",
        "rounded_delta",
        "static_delta",
        "seconds",
    )
    summary: dict[str, Any] = {}
    for key in summary_keys:
        mean, std = _mean_std([float(row[key]) for row in rows])
        summary[key] = {"mean": mean, "std": std}
    flat = {key: summary[key]["mean"] for key in summary_keys}
    status, checks = _decide(flat, cfg["thresholds"])
    per_seed = []
    for seed in cfg["eval"]["seeds"]:
        group = [row for row in rows if int(row["seed"]) == int(seed)]
        per_seed.append({"seed": int(seed), **{key: float(np.mean([row[key] for row in group])) for key in summary_keys}})
    status_doc = {
        "status": status,
        "checks": checks,
        "summary": summary,
        "per_seed": per_seed,
        "selection": raw["selection"],
        "wall_s": raw["wall_s"],
        "config_sha256": raw["config_sha256"],
        "n_clips": len(rows),
    }
    (EXP / "status.json").write_text(json.dumps(status_doc, indent=2) + "\n", encoding="utf-8")

    with (EXP / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# exp1_cpu_readout",
        "",
        f"Status: **{status}**. Metric: TAP-Vid first $\\delta^x_{{avg}}$ and average Jaccard on a 0–100 scale.",
        "The mean is unweighted over the 9 clips. Breakpoints are not in the status.",
        "",
        f"Selection on {raw['selection']['n_clips']} clips chose beta {raw['selection']['beta']} "
        f"and visibility `{raw['selection']['visibility']}` threshold `{raw['selection']['threshold']}`.",
        "",
        "| Clip | δ readout | δ argmax | δ rounded | δ static | AJ | OA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| s{row['seed']} {row['kind']} | {_fmt(row['readout_delta'])} | {_fmt(row['argmax_delta'])} | "
            f"{_fmt(row['rounded_delta'])} | {_fmt(row['static_delta'])} | {_fmt(row['readout_aj'])} | {_fmt(row['readout_oa'])} |"
        )
    lines += [
        "",
        f"Mean δ readout {_fmt(flat['readout_delta'])} ± {_fmt(summary['readout_delta']['std'])}. "
        f"AJ {_fmt(flat['readout_aj'])} ± {_fmt(summary['readout_aj']['std'])}.",
        "",
    ]
    (EXP / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    break_lines = [
        "# Breakpoints",
        "",
        "Seed 0. Same frozen beta and visibility as the eval. Not in the status.",
        "",
        "| Case | δ readout | δ argmax | δ rounded | δ static | AJ | OA |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in raw["breakpoints"]:
        break_lines.append(
            f"| {row['id']} | {_fmt(row['readout_delta'])} | {_fmt(row['argmax_delta'])} | "
            f"{_fmt(row['rounded_delta'])} | {_fmt(row['static_delta'])} | {_fmt(row['readout_aj'])} | {_fmt(row['readout_oa'])} |"
        )
    break_lines.append("")
    (EXP / "breakpoints.md").write_text("\n".join(break_lines) + "\n", encoding="utf-8")
    _plot(rows, kinds, cfg["thresholds"])
    print(status, {name: round(item["value"], 2) for name, item in ((c["name"], c) for c in checks)})


if __name__ == "__main__":
    main()
