"""Tables, the PASS rule, and the figure. Reads raw.json. Does not resimulate."""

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
EXP = APP / "experiments" / "exp1_cpu_grasp"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times", "Liberation Serif"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "figure.dpi": 200,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
    }
)

BLUE = "#0072B2"
GREEN = "#009E73"
VERM = "#D55E00"
GRAY = "#4D4D4D"
SKY = "#56B4E9"


def _bold_legend(ax: plt.Axes, **kwargs: Any) -> Any:
    legend = ax.legend(**kwargs)
    if legend is None:
        return None
    for text in legend.get_texts():
        text.set_fontweight("bold")
    title = legend.get_title()
    if title is not None:
        title.set_fontweight("bold")
    return legend


def _ratio(num: float, den: float) -> float:
    if abs(den) < 1e-12:
        return float("nan")
    return num / den


def _decide(cfg: dict[str, Any], gap: float, red_fail: float, red_unseen: float) -> str:
    bars = cfg["thresholds"]
    cap = float(bars["success_vs_static_max_abs_gap"])
    partial_gap = float(bars["success_vs_static_partial_abs_gap"])
    need = float(bars["mixed_vs_success_min_reduction_failures"])
    need_unseen = float(bars["mixed_vs_success_min_reduction_unseen"])
    partial = float(bars["partial_min_reduction"])
    if gap <= cap and red_fail >= need and red_unseen >= need_unseen:
        return "PASS"
    if gap <= partial_gap and red_fail >= partial and red_unseen >= partial and (red_fail >= need or red_unseen >= need_unseen):
        return "PARTIAL"
    return "FAIL"


def _seed_rows(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for seed, payload in sorted(raw["per_seed"].items(), key=lambda item: int(item[0])):
        rows.append({"seed": int(seed), **payload["scores"]})
    return rows


def _write_tables(cfg: dict[str, Any], raw: dict[str, Any], status: dict[str, Any]) -> None:
    lines = [
        f"# exp1_cpu_grasp — {status['status']}",
        "",
        "ADE is the mean Euclidean error of the object centre over frames 1–16.",
        "The gate uses the unweighted mean of the three seed means.",
        "Paper percentages are not re-measured.",
        "",
        "| Seed | Failure static | Failure success | Failure mix | Failure failures-only | Unseen success | Unseen mix | Holding success | Holding failures-only |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in _seed_rows(raw):
        fail = row["failure"]
        unseen = row["unseen"]
        hold = row["holding"]
        lines.append(
            "| {seed} | {fs:.4f} | {fu:.4f} | {fm:.4f} | {ff:.4f} | {us:.4f} | {um:.4f} | {hs:.4f} | {hf:.4f} |".format(
                seed=row["seed"],
                fs=fail["static"],
                fu=fail["success"],
                fm=fail["mixed"],
                ff=fail["failures_only"],
                us=unseen["success"],
                um=unseen["mixed"],
                hs=hold["success"],
                hf=hold["failures_only"],
            )
        )
    lines.extend(
        [
            "",
            f"Mean failure ADE static = {status['failure_static_m']:.4f} m.",
            f"Mean failure ADE success-only = {status['failure_success_m']:.4f} m.",
            f"Mean failure ADE success+failure = {status['failure_mixed_m']:.4f} m.",
            f"Success-only vs static absolute gap = {status['success_vs_static_gap']:.3f} (bar ≤ {status['bar_gap']:.2f}; signed (static-success)/static = {status['success_vs_static_signed']:.3f}).",
            f"Mix vs success-only on seen push/slip = {status['reduction_failures']:.3f} (bar ≥ {status['bar_reduction']:.2f}).",
            f"Mix vs success-only on unseen push/slip = {status['reduction_unseen']:.3f} (bar ≥ {status['bar_reduction_unseen']:.2f}).",
            f"Complementary probe: {status['complementary']}.",
            "",
        ]
    )
    (EXP / "results.md").write_text("\n".join(lines))
    with (EXP / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "seed",
                "split",
                "static",
                "success",
                "mixed",
                "failures_only",
                "static_fde",
                "success_fde",
                "mixed_fde",
                "n",
            ],
        )
        writer.writeheader()
        for row in _seed_rows(raw):
            for split in ("failure", "unseen", "holding"):
                scored = row[split]
                writer.writerow({"seed": row["seed"], "split": split, **{key: scored[key] for key in writer.fieldnames if key not in ("seed", "split")}})


def _write_breakpoints(raw: dict[str, Any]) -> None:
    seed0 = raw["per_seed"][str(raw_breakpoint_seed(raw))]
    bp = seed0["breakpoints"]
    lines = [
        "# Breakpoints",
        "",
        "Seed 0 only. Not part of the PASS rule. Fraction retrains use the breakpoint step budget in `config.yaml`, which is shorter than the official 800 steps, so the fraction-0 row is not the official success-only number.",
        "",
        "## Failure-data fraction",
        "",
        "Matched trajectory count. Fraction is the share drawn from commanded perturbations (position, orientation, early close, late close).",
        "",
        "| Fraction | Failure ADE (m) | Holding ADE (m) |",
        "|---:|---:|---:|",
    ]
    for row in bp["failure_fraction"]:
        lines.append(
            f"| {row['fraction']:.2f} | {row['failure']['mixed']:.4f} | {row['holding']['mixed']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Perturbation scale",
            "",
            "The frozen seed-0 success-only and success+failure models, on episodes regenerated at a scaled offset. `push/slip quota` is yes when the held-out filter found enough moving failures. Otherwise the row is every commanded episode at that scale, misses included.",
            "",
            "| Scale | Quota | n | Static | Success-only | Mix |",
            "|---:|:---:|---:|---:|---:|---:|",
        ]
    )
    for row in bp["perturbation_scale"]:
        quota = "yes" if row.get("enough") else "no"
        lines.append(
            f"| {row['scale']:.2f} | {quota} | {row['n']} | {row['static']:.4f} | {row['success']:.4f} | {row['mixed']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Horizon",
            "",
            "Same seed-0 failure episodes. ADE through frame H.",
            "",
            "| H | Static | Success-only | Mix |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in bp["horizon"]:
        fail = row["failure"]
        lines.append(f"| {row['horizon']} | {fail['static']:.4f} | {fail['success']:.4f} | {fail['mixed']:.4f} |")
    lines.append("")
    (EXP / "breakpoints.md").write_text("\n".join(lines))


def raw_breakpoint_seed(raw: dict[str, Any]) -> int:
    for seed, payload in raw["per_seed"].items():
        if payload.get("breakpoints"):
            return int(seed)
    raise RuntimeError("no breakpoint payload")


def _grouped_bars(ax: plt.Axes, raw: dict[str, Any]) -> None:
    splits = [("failure", "Seen failures"), ("unseen", "Unseen disks"), ("holding", "Holding")]
    models = [("static", "Static", GRAY), ("success", "Success-only", BLUE), ("mixed", "Success+failure", GREEN), ("failures_only", "Failures-only", VERM)]
    seeds = _seed_rows(raw)
    x = np.arange(len(splits), dtype=float)
    width = 0.18
    for i, (key, label, color) in enumerate(models):
        means = []
        stds = []
        for split, _title in splits:
            values = np.array([row[split][key] for row in seeds], dtype=np.float64)
            means.append(float(values.mean()))
            stds.append(float(values.std(ddof=1)))
        offset = (i - 1.5) * width
        ax.bar(x + offset, means, width=width, yerr=stds, color=color, label=label, capsize=2, error_kw={"linewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([title for _key, title in splits])
    ax.set_ylabel("Object-centre ADE (m)")
    ax.set_ylim(0.0, 0.105)
    ax.set_title("A  Trajectory error")
    _bold_legend(ax, frameon=False, fontsize=8, ncol=2, loc="upper right")


def _fraction_panel(ax: plt.Axes, raw: dict[str, Any]) -> None:
    bp = raw["per_seed"][str(raw_breakpoint_seed(raw))]["breakpoints"]["failure_fraction"]
    frac = [row["fraction"] for row in bp]
    ax.plot(frac, [row["failure"]["mixed"] for row in bp], color=VERM, marker="o", linewidth=2, label="Push/slip ADE")
    ax.plot(frac, [row["holding"]["mixed"] for row in bp], color=BLUE, marker="s", linewidth=2, label="Holding ADE")
    ax.set_xlabel("Failure fraction of the training set")
    ax.set_ylabel("Object-centre ADE (m)")
    ax.set_title("B  Failure fraction (seed 0)")
    _bold_legend(ax, frameon=False, fontsize=8)


def _scale_panel(ax: plt.Axes, raw: dict[str, Any]) -> None:
    bp = raw["per_seed"][str(raw_breakpoint_seed(raw))]["breakpoints"]["perturbation_scale"]
    scale = [row["scale"] for row in bp]
    ax.plot(scale, [row["static"] for row in bp], color=GRAY, marker="o", linewidth=2, label="Static")
    ax.plot(scale, [row["success"] for row in bp], color=BLUE, marker="s", linewidth=2, label="Success-only")
    ax.plot(scale, [row["mixed"] for row in bp], color=GREEN, marker="D", linewidth=2, label="Success+failure")
    ax.set_xlabel("Perturbation scale")
    ax.set_ylabel("Object-centre ADE (m)")
    ax.set_title("C  Perturbation scale (seed 0)")
    _bold_legend(ax, frameon=False, fontsize=8)


def _horizon_panel(ax: plt.Axes, raw: dict[str, Any]) -> None:
    bp = raw["per_seed"][str(raw_breakpoint_seed(raw))]["breakpoints"]["horizon"]
    horizon = [row["horizon"] for row in bp]
    ax.plot(horizon, [row["failure"]["static"] for row in bp], color=GRAY, marker="o", linewidth=2, label="Static")
    ax.plot(horizon, [row["failure"]["success"] for row in bp], color=BLUE, marker="s", linewidth=2, label="Success-only")
    ax.plot(horizon, [row["failure"]["mixed"] for row in bp], color=GREEN, marker="D", linewidth=2, label="Success+failure")
    ax.set_xlabel("Horizon H (frames)")
    ax.set_ylabel("Object-centre ADE (m)")
    ax.set_title("D  Horizon (seed 0)")
    _bold_legend(ax, frameon=False, fontsize=8)


def _plot(raw: dict[str, Any], status: dict[str, Any]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.3), constrained_layout=True)
    _grouped_bars(axes[0, 0], raw)
    _fraction_panel(axes[0, 1], raw)
    _scale_panel(axes[1, 0], raw)
    _horizon_panel(axes[1, 1], raw)
    fig.suptitle(
        f"WorldReforge analogue  ·  {status['status']}  ·  "
        f"seen reduction {status['reduction_failures']:.0%}  ·  unseen {status['reduction_unseen']:.0%}",
        fontweight="bold",
        fontsize=11,
    )
    fig.savefig(EXP / "plot.png", bbox_inches="tight")
    fig.savefig(EXP / "plot.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    raw = json.loads((EXP / "raw.json").read_text())
    mean = raw["mean"]
    fail = mean["failure"]
    unseen = mean["unseen"]
    holding = mean["holding"]
    ade_static = float(fail["static"]["mean"])
    ade_success = float(fail["success"]["mean"])
    ade_mixed = float(fail["mixed"]["mean"])
    gap = abs(_ratio(ade_static - ade_success, ade_static))
    red_fail = _ratio(ade_success - ade_mixed, ade_success)
    red_unseen = _ratio(float(unseen["success"]["mean"]) - float(unseen["mixed"]["mean"]), float(unseen["success"]["mean"]))
    status_name = _decide(cfg, gap, red_fail, red_unseen)
    comp_fail = float(fail["failures_only"]["mean"]) < ade_success
    comp_hold = float(holding["success"]["mean"]) < float(holding["failures_only"]["mean"])
    complementary = "supported" if comp_fail and comp_hold else "not supported"
    status = {
        "status": status_name,
        "failure_static_m": ade_static,
        "failure_success_m": ade_success,
        "failure_mixed_m": ade_mixed,
        "failure_failures_only_m": float(fail["failures_only"]["mean"]),
        "unseen_static_m": float(unseen["static"]["mean"]),
        "unseen_success_m": float(unseen["success"]["mean"]),
        "unseen_mixed_m": float(unseen["mixed"]["mean"]),
        "holding_static_m": float(holding["static"]["mean"]),
        "holding_success_m": float(holding["success"]["mean"]),
        "holding_mixed_m": float(holding["mixed"]["mean"]),
        "holding_failures_only_m": float(holding["failures_only"]["mean"]),
        "success_vs_static_gap": gap,
        "success_vs_static_signed": _ratio(ade_static - ade_success, ade_static),
        "reduction_failures": red_fail,
        "reduction_unseen": red_unseen,
        "mixed_vs_static_failures": _ratio(ade_static - ade_mixed, ade_static),
        "mixed_vs_static_unseen": _ratio(float(unseen["static"]["mean"]) - float(unseen["mixed"]["mean"]), float(unseen["static"]["mean"])),
        "bar_gap": float(cfg["thresholds"]["success_vs_static_max_abs_gap"]),
        "bar_reduction": float(cfg["thresholds"]["mixed_vs_success_min_reduction_failures"]),
        "bar_reduction_unseen": float(cfg["thresholds"]["mixed_vs_success_min_reduction_unseen"]),
        "complementary": complementary,
        "complementary_failure_direction": comp_fail,
        "complementary_holding_direction": comp_hold,
        "seconds": raw["seconds"],
        "n_params": raw["n_params"],
        "grad_rel_error": raw["grad_rel_error"],
        "checks": {
            "static_gap": bool(gap <= float(cfg["thresholds"]["success_vs_static_max_abs_gap"])),
            "seen_reduction": bool(red_fail >= float(cfg["thresholds"]["mixed_vs_success_min_reduction_failures"])),
            "unseen_reduction": bool(red_unseen >= float(cfg["thresholds"]["mixed_vs_success_min_reduction_unseen"])),
        },
    }
    (EXP / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    _write_tables(cfg, raw, status)
    _write_breakpoints(raw)
    _plot(raw, status)
    print(json.dumps({"status": status_name, "gap": gap, "reduction_failures": red_fail, "reduction_unseen": red_unseen, "complementary": complementary}, indent=2))


if __name__ == "__main__":
    main()
