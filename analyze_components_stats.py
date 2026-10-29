
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


CSV_PATH = Path("outputs/diagnostics/components/component_details.csv")
OUTPUT_DIR = Path("outputs/diagnostics/components/statistics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Component CSV not found: {CSV_PATH.resolve()}")

    df = pd.read_csv(CSV_PATH)

    required = {
        "image",
        "threshold",
        "area",
        "aspect_ratio",
        "peak_contrast",
        "mean_contrast",
        "overlaps_target",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")

    df["overlaps_target"] = (
        df["overlaps_target"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
    )

    df = df.dropna(subset=["overlaps_target"])

    for threshold, subset in df.groupby("threshold"):
        print(f"\n{'=' * 72}")
        print(f"THRESHOLD {threshold}")
        print(f"{'=' * 72}")

        for overlaps, label in [
            (True, "Components overlapping target"),
            (False, "Components without target overlap"),
        ]:
            group = subset[subset["overlaps_target"] == overlaps]

            print(f"\n{label}: {len(group)} components")

            if group.empty:
                continue

            print(
                group[
                    ["area", "aspect_ratio", "peak_contrast", "mean_contrast"]
                ].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(2)
            )

        # Save the raw component rows with class labels for further inspection.
        subset.to_csv(
            OUTPUT_DIR / f"components_threshold_{threshold}.csv",
            index=False,
        )

        # Plot distributions separately to make differences visible.
        features = [
            ("area", "Component area (pixels)"),
            ("aspect_ratio", "Aspect ratio"),
            ("peak_contrast", "Peak contrast"),
            ("mean_contrast", "Mean contrast"),
        ]

        for column, label in features:
            fig, ax = plt.subplots(figsize=(8, 5))

            for overlaps, group_label in [
                (True, "Overlaps target"),
                (False, "No target overlap"),
            ]:
                values = subset.loc[
                    subset["overlaps_target"] == overlaps, column
                ].dropna()

                if len(values):
                    # Log scale makes heavy-tailed distributions easier to read.
                    ax.hist(
                        values,
                        bins=30,
                        alpha=0.55,
                        label=group_label,
                    )

            if column == "area":
                ax.set_xscale("log")

            ax.set_title(f"Threshold {threshold}: {label}")
            ax.set_xlabel(label)
            ax.set_ylabel("Number of components")
            ax.legend()
            fig.tight_layout()

            safe_name = column.replace(" ", "_")
            fig.savefig(
                OUTPUT_DIR / f"threshold_{threshold}_{safe_name}.png",
                dpi=160,
            )
            plt.close(fig)

    print(f"\nStatistics and plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
