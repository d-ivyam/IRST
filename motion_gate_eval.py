"""SIMULATED tracking with and without the motion gate, on NEW sequence seeds.

Post-hoc design change motivated by the earlier tracking result (persistent
clutter was confirmed like a target): a confirmed track is reported only if its
filtered position moved > 2 px over the last 10 frames. The 2 px minimum is
declared in advance and not tuned.

Same speeds, alphas, cutoffs and sequence count as simulate_tracking.py, but seed
20261102 (the earlier results used 20261031; the sanity check used 9001/9002).
Val images only, single process, resumable (cache outputs/cache/tracking/).
Writes outputs/metrics/motion_gate_results.csv and motion_gate_by_speed.csv.
"""

from pathlib import Path
import time

import numpy as np

from simulate_tracking import (
    ALPHAS, CUTOFFS, SPEEDS, TOL, all_specs, cache_path, load_detections, log, stage_detect,
    write_csv,
)
from src.data import load_split
from src.pipeline import load_config
from src.synthetic import val_library
from src.tracking import run_tracker, sequence_metrics


NEW_SEED = 20261102
MOTION_GATE_PX = 2.0          # declared in advance; not tuned
GATES = {"no gate": None, "gate 2 px": MOTION_GATE_PX}
RESULTS = Path("outputs/metrics/motion_gate_results.csv")
BY_SPEED = Path("outputs/metrics/motion_gate_by_speed.csv")


def main():
    log("Loading val library (inpainted backgrounds, targets <= 150 px)")
    library = val_library(load_split("val"))
    config = load_config("outputs/final_config.json")
    specs = all_specs(NEW_SEED)
    assert NEW_SEED not in (20261031, 9001, 9002)
    stage_detect(library, config, specs)

    log(f"Tracking {len(specs)} sequences x {len(CUTOFFS)} cutoffs x {len(GATES)} gate settings")
    start = time.time()
    rows = []
    for n, spec in enumerate(specs, 1):
        per_frame, truth, meta = load_detections(cache_path(spec))
        for cutoff in CUTOFFS:
            detections = [c[s >= cutoff] for c, _, s in per_frame]
            for label, gate in GATES.items():
                tracks = run_tracker(detections, {"motion_gate_px": gate})
                m = sequence_metrics(truth, detections, tracks, TOL)
                rows.append({"speed": meta["speed"], "alpha": meta["alpha"], "k": meta["k"],
                             "seed": NEW_SEED, "cutoff": cutoff, "gate": label, **m})
        if n % 12 == 0:
            log(f"  tracked {n}/{len(specs)} sequences ({time.time() - start:.0f}s)")
    write_csv(rows, RESULTS)

    summary = []
    for cutoff in CUTOFFS:
        for speed in SPEEDS + ("all",):
            entry = {"cutoff": cutoff, "speed": speed}
            for label in GATES:
                group = [r for r in rows if r["cutoff"] == cutoff and r["gate"] == label
                         and (speed == "all" or r["speed"] == speed)]
                entry["det_Pd"] = float(np.mean([r["det_Pd"] for r in group]))
                entry["det_false_per_frame"] = float(np.mean([r["det_false_per_frame"] for r in group]))
                entry[f"track_Pd ({label})"] = float(np.mean([r["track_Pd"] for r in group]))
                entry[f"false_track_frames_per_frame ({label})"] = float(
                    np.mean([r["false_track_frames_per_frame"] for r in group]))
            summary.append(entry)
    write_csv(summary, BY_SPEED)

    print(f"\nSIMULATED, seed {NEW_SEED}, {len(specs) // len(SPEEDS)} sequences per speed "
          f"(all alphas pooled); motion gate = net displacement > {MOTION_GATE_PX} px over 10 frames")
    print(f"{'cutoff':>6} {'speed':>5} {'detPd':>6} {'detFA/f':>8} | {'trkPd':>6} {'FA/f':>7} | "
          f"{'trkPd+g':>7} {'FA/f+g':>7}")
    for e in summary:
        print(f"{e['cutoff']:>6} {str(e['speed']):>5} {e['det_Pd']:>6.3f} {e['det_false_per_frame']:>8.3f} | "
              f"{e['track_Pd (no gate)']:>6.3f} {e['false_track_frames_per_frame (no gate)']:>7.3f} | "
              f"{e['track_Pd (gate 2 px)']:>7.3f} {e['false_track_frames_per_frame (gate 2 px)']:>7.3f}")
    log(f"Saved {RESULTS}, {BY_SPEED}")


if __name__ == "__main__":
    main()
