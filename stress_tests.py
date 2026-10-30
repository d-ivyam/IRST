"""Task 1: SIMULATED single-frame stress tests with the frozen pipeline.

Every val target <= 150 px is inserted into inpainted val backgrounds (3 random
placements per target, away from the border), so ground truth is exact. Four
one-factor sweeps from the baseline setting (alpha 1.0, no noise, no blur, scale 1.0):
  alpha  {1.0, 0.75, 0.5, 0.35, 0.25}    target contrast
  noise  {0, 2, 4, 8}                     additive Gaussian sigma (gray levels)
  blur   {0, 0.7, 1.4}                    target PSF sigma (px)
  scale  {1.0, 0.75, 0.5}                 global downscale (range), mask max-pooled
For each setting: Pd/Fa at cutoffs 0.8 (frozen) and 0.5, candidate-stage Pd before
the rejector (overlap and centroid), and the baseline local contrast at threshold 25.
Single process, resumable (per-batch cache in outputs/cache/stress/).
"""

from datetime import datetime
from pathlib import Path
import csv
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.components import extract_components, image_counts, summarize_counts
from src.data import load_split
from src.detector import calculate_local_contrast
from src.pipeline import load_config, score_candidates
from src.synthetic import add_noise, blur_target, downscale, fits, insert, val_library


SEED = 20261101
PLACEMENTS = 3
BORDER = 8
BATCH = 36
CUTOFFS = (0.8, 0.5)
BASELINE_THRESHOLD = 25
SWEEPS = {
    "alpha": [1.0, 0.75, 0.5, 0.35, 0.25],
    "noise": [0, 2, 4, 8],
    "blur": [0, 0.7, 1.4],
    "scale": [1.0, 0.75, 0.5],
}
BASE = {"alpha": 1.0, "noise": 0, "blur": 0, "scale": 1.0}
CACHE = Path("outputs/cache/stress")
RESULTS = Path("outputs/metrics/stress_results.csv")
FIGURES = Path("outputs/figures")


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def settings():
    """Unique settings: the baseline plus one factor changed at a time."""
    out = [dict(BASE)]
    for factor, values in SWEEPS.items():
        for value in values:
            s = dict(BASE, **{factor: value})
            if s not in out:
                out.append(s)
    return out


def setting_key(s):
    return f"a{s['alpha']}_n{s['noise']}_b{s['blur']}_s{s['scale']}"


def placements(library):
    """Fixed (target index, background name, centre) placements, border-free."""
    backgrounds, targets = library
    names = sorted(backgrounds)
    out = []
    for ti, target in enumerate(targets):
        for j in range(PLACEMENTS):
            rng = np.random.default_rng([SEED, ti, j])
            name = names[rng.integers(len(names))]
            shape = backgrounds[name].shape
            for _ in range(50):
                centre = (rng.uniform(0, shape[1]), rng.uniform(0, shape[0]))
                if fits(shape, blur_target(target, max(SWEEPS["blur"])), centre, BORDER):
                    out.append((ti, j, name, centre))
                    break
    return out


def compose(library, placement, s):
    backgrounds, targets = library
    ti, j, name, centre = placement
    target = blur_target(targets[ti], s["blur"])
    image, mask = insert(backgrounds[name], target, centre, s["alpha"])
    image = add_noise(image, s["noise"], np.random.default_rng([SEED, ti, j, 99]))
    return downscale(image, mask, s["scale"])


def run_batch(library, config, s, batch, items):
    path = CACHE / f"{setting_key(s)}_b{batch:02d}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    samples = []
    for k, placement in enumerate(items):
        image, mask = compose(library, placement, s)
        samples.append((f"p{batch}_{k}", image, mask))
    candidate_sets, scores = score_candidates(samples, config, workers=0)
    records = []
    for (name, image, mask), c, sc in zip(samples, candidate_sets, scores):
        base = extract_components(calculate_local_contrast(image, 15) > BASELINE_THRESHOLD, mask)
        records.append({"components": c["components"], "scores": sc,
                        "baseline": image_counts(base)})
    path.write_bytes(pickle.dumps(records))
    return records


def summarize(records):
    row = {}
    for cutoff in CUTOFFS:
        r = summarize_counts([image_counts(x["components"], x["scores"] >= cutoff) for x in records])
        row[f"Pd@{cutoff}"], row[f"Fa@{cutoff}"] = r["Pd"], r["Fa_x1e6"]
    all_candidates = summarize_counts([image_counts(x["components"]) for x in records])
    row["candidate_Pd_overlap"] = all_candidates["Pd_overlap"]
    row["candidate_Pd_centroid"] = all_candidates["Pd"]
    base = summarize_counts([x["baseline"] for x in records])
    row["baseline_Pd"], row["baseline_Fa"] = base["Pd"], base["Fa_x1e6"]
    row["targets"] = all_candidates["targets"]
    row["candidates_per_image"] = float(np.mean([len(x["scores"]) for x in records]))
    return row


def figures(rows):
    labels = {"alpha": "target contrast alpha (1 = original)", "noise": "added noise sigma (gray levels)",
              "blur": "target blur sigma (px)", "scale": "downscale factor (range simulation)"}
    for factor in SWEEPS:
        group = sorted([r for r in rows if r["sweep"] == factor], key=lambda r: r["value"])
        x = [r["value"] for r in group]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
        a1.plot(x, [r["Pd@0.8"] for r in group], "o-", label="frozen pipeline, cutoff 0.8")
        a1.plot(x, [r["Pd@0.5"] for r in group], "s--", label="frozen pipeline, cutoff 0.5")
        a1.plot(x, [r["candidate_Pd_overlap"] for r in group], "^:", label="candidates before rejector (overlap)")
        a1.plot(x, [r["baseline_Pd"] for r in group], "x-", color="gray", label="baseline local contrast > 25")
        a1.set_ylim(0, 1.02), a1.set_ylabel("Pd"), a1.set_xlabel(labels[factor])
        a1.grid(True, alpha=0.3), a1.legend(fontsize=7)
        a2.plot(x, [max(r["Fa@0.8"], 0.1) for r in group], "o-", label="cutoff 0.8")
        a2.plot(x, [max(r["Fa@0.5"], 0.1) for r in group], "s--", label="cutoff 0.5")
        a2.plot(x, [max(r["baseline_Fa"], 0.1) for r in group], "x-", color="gray", label="baseline > 25")
        a2.set_yscale("log"), a2.set_ylabel("Fa (x1e-6; 0 drawn at 0.1)"), a2.set_xlabel(labels[factor])
        a2.grid(True, which="both", alpha=0.3), a2.legend(fontsize=7)
        if factor in ("alpha", "scale"):
            a1.invert_xaxis(), a2.invert_xaxis()
        fig.suptitle(f"SIMULATED stress test ({factor}): val targets inserted into inpainted val "
                     f"backgrounds, {group[0]['targets']} targets per setting", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIGURES / f"stress_{factor}.png", dpi=130)
        plt.close(fig)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    log("Loading val library")
    library = val_library(load_split("val"))
    config = load_config("outputs/final_config.json")
    items = placements(library)
    batches = [items[i:i + BATCH] for i in range(0, len(items), BATCH)]
    todo = [(s, b) for s in settings() for b in range(len(batches))
            if not (CACHE / f"{setting_key(s)}_b{b:02d}.pkl").exists()]
    log(f"{len(items)} placements ({len(library[1])} targets x {PLACEMENTS}), {len(settings())} "
        f"settings, {len(batches)} batches each; {len(todo)} batches to run")
    log(f"Estimated runtime: ~{len(todo) * BATCH * 0.5 / 60:.0f} min at ~0.5 s/image "
        f"(noise settings are slower: more candidate blobs)")

    start = time.time()
    for n, (s, b) in enumerate(todo, 1):
        t0 = time.time()
        run_batch(library, config, s, b, batches[b])
        log(f"  batch {n}/{len(todo)} {setting_key(s)} #{b} in {time.time() - t0:.0f}s; "
            f"ETA {(time.time() - start) / n * (len(todo) - n) / 60:.1f} min")

    rows = []
    for factor, values in SWEEPS.items():
        for value in values:
            s = dict(BASE, **{factor: value})
            records = [r for b in range(len(batches)) for r in run_batch(library, config, s, b, batches[b])]
            rows.append({"sweep": factor, "value": value, **summarize(records)})
    with RESULTS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    figures(rows)
    log(f"Saved {RESULTS} and outputs/figures/stress_*.png")
    print(f"{'sweep':6s} {'value':>6} {'Pd@0.8':>7} {'Fa@0.8':>8} {'Pd@0.5':>7} {'Fa@0.5':>8} "
          f"{'candOvl':>7} {'candCen':>7} {'basePd':>7} {'baseFa':>8} {'cand/img':>8}")
    for r in rows:
        print(f"{r['sweep']:6s} {r['value']:>6} {r['Pd@0.8']:>7.3f} {r['Fa@0.8']:>8.1f} "
              f"{r['Pd@0.5']:>7.3f} {r['Fa@0.5']:>8.1f} {r['candidate_Pd_overlap']:>7.3f} "
              f"{r['candidate_Pd_centroid']:>7.3f} {r['baseline_Pd']:>7.3f} {r['baseline_Fa']:>8.1f} "
              f"{r['candidates_per_image']:>8.0f}")


if __name__ == "__main__":
    main()
