"""Task C: cutoff robustness from the grouped CV held-out folds (read-only).

Reads outputs/metrics/cv_fold_sweeps.csv (Task B), plots held-out Pd and Fa
against the cutoff for each fold (thin) and their mean (thick), and reports
the cutoff ranges where the mean held-out Pd stays >= 0.95 and >= 0.90 with
the mean Fa over each range. No cutoff is applied to the test split.
"""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.curves import contiguous_ranges


FIXED_CUTOFF = 0.8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/metrics/cv_fold_sweeps.csv")
    parser.add_argument("--figure", default="outputs/figures/cv_cutoff_robustness.png")
    parser.add_argument("--output", default="outputs/metrics/cv_cutoff_ranges.csv")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    cutoffs = np.sort(data.cutoff.unique())
    pd_table = data.pivot(index="cutoff", columns="fold", values="Pd").loc[cutoffs]
    fa_table = data.pivot(index="cutoff", columns="fold", values="Fa_x1e6").loc[cutoffs]
    mean_pd, mean_fa = pd_table.mean(axis=1).values, fa_table.mean(axis=1).values

    rows = []
    for level in (0.95, 0.90):
        for start, end in contiguous_ranges(cutoffs, mean_pd >= level) or [(np.nan, np.nan)]:
            inside = (cutoffs >= start) & (cutoffs <= end)
            rows.append({
                "mean_Pd_level": level, "cutoff_from": start, "cutoff_to": end,
                "mean_Fa_avg": float(mean_fa[inside].mean()) if inside.any() else np.nan,
                "mean_Fa_at_from": float(mean_fa[inside][0]) if inside.any() else np.nan,
                "mean_Fa_at_to": float(mean_fa[inside][-1]) if inside.any() else np.nan,
                "min_fold_Pd_in_range": float(pd_table.values[inside].min()) if inside.any() else np.nan,
            })
    pd.DataFrame(rows).to_csv(args.output, index=False)

    i_fixed = int(np.argmin(np.abs(cutoffs - FIXED_CUTOFF)))
    print("Cutoff ranges where the mean held-out Pd stays at or above a level:")
    for r in rows:
        print(f"  mean Pd >= {r['mean_Pd_level']:.2f}: cutoff {r['cutoff_from']:.3f}-{r['cutoff_to']:.3f}, "
              f"mean Fa avg {r['mean_Fa_avg']:.1f} (from {r['mean_Fa_at_from']:.1f} to "
              f"{r['mean_Fa_at_to']:.1f}), lowest single-fold Pd in range "
              f"{r['min_fold_Pd_in_range']:.3f}")
    print(f"At cutoff {FIXED_CUTOFF}: mean Pd {mean_pd[i_fixed]:.3f} "
          f"(folds {', '.join(f'{v:.3f}' for v in pd_table.values[i_fixed])}), "
          f"mean Fa {mean_fa[i_fixed]:.1f}")

    fig, (ax_pd, ax_fa) = plt.subplots(2, 1, figsize=(8, 7.5), sharex=True)
    for fold in pd_table.columns:
        ax_pd.plot(cutoffs, pd_table[fold], linewidth=0.8, alpha=0.6, label=f"fold {fold}")
        ax_fa.plot(cutoffs, np.maximum(fa_table[fold], 0.1), linewidth=0.8, alpha=0.6)
    ax_pd.plot(cutoffs, mean_pd, color="black", linewidth=2.5, label="mean")
    ax_fa.plot(cutoffs, np.maximum(mean_fa, 0.1), color="black", linewidth=2.5)
    for level, style in ((0.95, ":"), (0.90, "--")):
        ax_pd.axhline(level, color="gray", linestyle=style, linewidth=1)
    for ax in (ax_pd, ax_fa):
        ax.axvline(FIXED_CUTOFF, color="red", linewidth=1)
        ax.grid(True, alpha=0.3)
    ax_pd.text(FIXED_CUTOFF, 0.52, " final cutoff 0.8", color="red", fontsize=8)
    ax_pd.set_ylim(0.5, 1.0)
    ax_pd.set_ylabel("held-out Pd (centroid, 3 px)")
    ax_pd.set_title("Grouped 5-fold CV on train+val: held-out Pd and Fa vs cutoff")
    ax_pd.legend(fontsize=7, loc="lower left")
    ax_fa.set_yscale("log")
    ax_fa.set_ylabel("held-out Fa (x1e-6)")
    ax_fa.set_xlabel("cutoff on mean(GBM, CNN-with-features) probability")
    fig.tight_layout()
    Path(args.figure).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=150)
    print(f"Saved: {args.output}, {args.figure}")


if __name__ == "__main__":
    main()
