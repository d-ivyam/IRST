"""Step 9: Pd on val at the chosen operating point by target size and contrast.

Size buckets use the GT component area (<10, 10-30, >30 px). Contrast is the
target's peak intensity minus the mean of a ring 3-6 px around it; buckets
are terciles over val targets. The baseline (local contrast > 25) is shown
for reference. Writes outputs/metrics/breakdown_val.csv.
"""

from pathlib import Path
import argparse
import csv

import cv2
import numpy as np

from src.components import extract_components, match_pairs
from src.data import load_split
from src.detector import calculate_local_contrast
from src.pipeline import load_config, score_candidates


BASELINE_THRESHOLD = 25


def target_properties(image, mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8)
    inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    pixels = image.astype(np.float32)
    props = []
    for target in range(1, count):
        blob = (labels == target).astype(np.uint8)
        ring = cv2.dilate(blob, outer).astype(bool) & ~cv2.dilate(blob, inner).astype(bool)
        contrast = float(pixels[blob > 0].max() - pixels[ring].mean())
        props.append((int(stats[target, cv2.CC_STAT_AREA]), contrast))
    return props


def size_bucket(area):
    return "<10 px" if area < 10 else ("10-30 px" if area <= 30 else ">30 px")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="outputs/final_config.json")
    args = parser.parse_args()
    config = load_config(args.config)

    samples = load_split("val")
    candidate_sets, scores = score_candidates(samples, config)

    records = []
    for (name, image, mask), c, s in zip(samples, candidate_sets, scores):
        keep = s >= config["cutoff"]
        comps = c["components"]
        _, detected = match_pairs(comps["centroids"][keep], comps["gt_centroids"])

        baseline = extract_components(
            calculate_local_contrast(image, 15) > BASELINE_THRESHOLD, mask)
        _, baseline_detected = match_pairs(baseline["centroids"], baseline["gt_centroids"])

        for t, (area, contrast) in enumerate(target_properties(image, mask)):
            records.append({"image": name, "area": area, "contrast": contrast,
                            "detected": bool(detected[t]),
                            "baseline_detected": bool(baseline_detected[t])})

    contrasts = np.array([r["contrast"] for r in records])
    low, high = np.quantile(contrasts, [1 / 3, 2 / 3])
    for r in records:
        r["size"] = size_bucket(r["area"])
        r["contrast_tercile"] = ("low" if r["contrast"] <= low
                                 else "mid" if r["contrast"] <= high else "high")

    print(f"Val targets: {len(records)}; contrast tercile edges {low:.1f}, {high:.1f} gray levels")
    print(f"Operating point: {config['rejector']} cutoff {config['cutoff']}\n")
    print("| group | targets | Pd (final) | Pd (baseline thr 25) |")
    print("|---|---|---|---|")
    groups = [("size", b) for b in ("<10 px", "10-30 px", ">30 px")]
    groups += [("contrast_tercile", b) for b in ("low", "mid", "high")]
    out = []
    for key, bucket in groups + [(None, "all")]:
        members = [r for r in records if key is None or r[key] == bucket]
        pd_final = np.mean([r["detected"] for r in members]) if members else float("nan")
        pd_base = np.mean([r["baseline_detected"] for r in members]) if members else float("nan")
        label = bucket if key is None else f"{key.split('_')[0]} {bucket}"
        print(f"| {label} | {len(members)} | {pd_final:.3f} | {pd_base:.3f} |")
        out.append({"group": label, "targets": len(members),
                    "Pd_final": pd_final, "Pd_baseline": pd_base})

    missed = [r for r in records if not r["detected"]]
    print("\nMissed targets:")
    for r in missed:
        print(f"  {r['image']}: area {r['area']}, contrast {r['contrast']:.1f}")

    path = Path("outputs/metrics/breakdown_val.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    main()
