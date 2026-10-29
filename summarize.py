"""Headline table and Pd-vs-Fa plot over all runs on val.

Reads outputs/metrics/results_NN_<name>_val.csv for NN >= 02 (00/01 used
coarse grids and are superseded by 02/03), writes
outputs/metrics/summary_val.csv, outputs/figures/pd_fa_val.png and prints a
markdown table.
"""

from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.curves import PD_TARGETS, curve_summary, format_fa


METRICS_DIR = Path("outputs/metrics")
FIGURE_DIR = Path("outputs/figures")
PATTERN = re.compile(r"results_(\d\d)_(.+)_val\.csv$")
GOAL_FA = 480.0
# baseline, ring, multi-scale, top-hat 9, area filter, GBM, CNN, GBM+CNN
KEY_RUNS = {"02", "04", "06", "08", "10", "12", "13", "14"}


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("Pd", "Fa_x1e6", "nIoU", "Pd_overlap"):
            row[key] = float(row[key])
    return rows


def collect_runs():
    runs = []
    for path in sorted(METRICS_DIR.glob("results_*_val.csv")):
        match = PATTERN.match(path.name)
        if not match or int(match.group(1)) < 2:
            continue
        runs.append((match.group(1), match.group(2), read_rows(path)))
    return runs


def main():
    runs = collect_runs()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    summaries = []
    for run, name, rows in runs:
        summary = curve_summary(rows)
        summaries.append({"run": run, "name": name, **summary})

    fields = list(summaries[0].keys())
    with (METRICS_DIR / "summary_val.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)

    header = "| run | method | " + " | ".join(f"Fa@Pd{t:.2f}" for t in PD_TARGETS)
    header += " | best nIoU | max Pd |"
    print(header)
    print("|" + "---|" * (header.count("|") - 1))
    for s in summaries:
        fas = " | ".join(format_fa(s[f"Fa@{t:.2f}"]) for t in PD_TARGETS)
        print(f"| {s['run']} | {s['name']} | {fas} | {s['best_nIoU']:.3f} "
              f"| {s['max_Pd']:.3f} |")

    plot(runs, FIGURE_DIR / "pd_fa_val.png", "SIRST val: Pd vs Fa (all runs)")
    key_runs = [r for r in runs if r[0] in KEY_RUNS]
    plot(key_runs, FIGURE_DIR / "pd_fa_val_key.png", "SIRST val: Pd vs Fa (ablation)")


def plot(runs, path, title):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for run, name, rows in runs:
        points = sorted(rows, key=lambda r: r["Fa_x1e6"])
        fa = [max(r["Fa_x1e6"], 0.1) for r in points]
        ax.plot(fa, [r["Pd"] for r in points], marker=".", label=f"{run} {name}")
    ax.axhline(0.95, color="gray", linestyle=":", linewidth=1)
    ax.axvline(GOAL_FA, color="gray", linestyle="--", linewidth=1)
    ax.text(GOAL_FA, 0.52, " goal Fa 480", color="gray", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Fa (x1e-6, false-alarm pixels / pixels)")
    ax.set_ylabel("Pd (centroid within 3 px)")
    ax.set_ylim(0.5, 1.0)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
