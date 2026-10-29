"""Ablation table on val: Fa at Pd 0.95/0.90 and best nIoU per pipeline stage.

Writes outputs/metrics/ablation_val.csv and prints a markdown table.
Rows whose results file does not exist yet are skipped.
"""

from pathlib import Path
import csv

from src.curves import curve_summary, format_fa
from summarize import METRICS_DIR, read_rows


# (label, results file, note)
ABLATION = [
    ("baseline (local contrast, 15x15)", "results_02_baseline_fine_val.csv", ""),
    ("+ ring contrast (15/5, sigma)", "results_04_ring_contrast_val.csv", ""),
    ("+ multi-scale (9/3, 15/5, 21/7)", "results_06_multiscale_ring_val.csv", ""),
    ("+ area filter (min 8, max 50)", "results_10_multiscale_area_8_50_val.csv",
     "val-chosen; does not transfer to train"),
    ("+ gradient boosting (instead of area filter)", "results_12_gbm_val.csv",
     "candidates sigma 2.0"),
    ("+ tiny CNN (instead of GBM)", "results_13_cnn_val.csv", "candidates sigma 2.0"),
    ("+ GBM and CNN averaged", "results_14_gbm_cnn_val.csv", "candidates sigma 2.0"),
    ("+ CNN with handcrafted features", "results_15_cnn_features_val.csv",
     "candidates sigma 2.0"),
    ("+ GBM and CNN-with-features averaged (final)",
     "results_16_gbm_cnn_features_val.csv", "candidates sigma 2.0"),
]


def main():
    out = []
    for label, filename, note in ABLATION:
        path = METRICS_DIR / filename
        if not path.exists():
            continue
        summary = curve_summary(read_rows(path))
        out.append({"stage": label, "file": filename, **summary, "note": note})

    print("| stage | Fa@Pd0.95 | Fa@Pd0.90 | best nIoU | note |")
    print("|---|---|---|---|---|")
    for row in out:
        print(f"| {row['stage']} | {format_fa(row['Fa@0.95'])} | "
              f"{format_fa(row['Fa@0.90'])} | {row['best_nIoU']:.3f} | {row['note']} |")

    path = METRICS_DIR / "ablation_val.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
