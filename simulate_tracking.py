"""Task 2: SIMULATED tracking with the frozen per-frame detector.

Stages (each resumes from disk):
  1. generate + detect: 4 speeds x 3 alphas x 8 sequences of 60 frames built from
     val backgrounds and val targets (src/synthetic.py); the frozen pipeline runs on
     every frame (single process) and per-frame candidates/scores are cached in
     outputs/cache/tracking/.
  2. track + metrics at the cutoffs declared in advance (0.8 frozen, 0.5, 0.25):
     outputs/metrics/tracking_results.csv (per sequence), tracking_cells.csv.
  3. figure outputs/figures/tracking_summary.png.
  4. demos: tracking_demo.mp4/.gif + tracking_montage.png (speed 2, alpha 0.5,
     cutoff 0.5) and tracking_demo_fast_dim.* (speed 4, alpha 0.35, cutoff 0.5).

    python simulate_tracking.py            # all stages (resumable)
    python simulate_tracking.py --sanity   # the single tracker sanity check
"""

from datetime import datetime
from pathlib import Path
import argparse
import csv
import json
import math
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_split
from src.pipeline import load_config, score_candidates
from src.synthetic import add_noise, fits, insert, shift_image, val_library
from src.tracking import TRACKER, run_tracker, sequence_metrics


SEED = 20261031
FRAMES = 60
SPEEDS = (0.5, 1.0, 2.0, 4.0)
ALPHAS = (1.0, 0.5, 0.35)
SEQUENCES = 8
CUTOFFS = (0.8, 0.5, 0.25)            # declared in advance; all three reported
JITTER = 1.5
TEMPORAL_NOISE = 2.0
VELOCITY_NOISE = 0.05                 # px/frame per frame, per axis
TWO_TARGET_PROB = 0.25
MIN_SEPARATION = 12.0
BORDER = 4
TOL = 3.0
SANITY_SEEDS = (9001, 9002)           # not in the evaluation set

CACHE = Path("outputs/cache/tracking")
RESULTS = Path("outputs/metrics/tracking_results.csv")
CELLS = Path("outputs/metrics/tracking_cells.csv")
FIGURES = Path("outputs/figures")
CONFIG_PATH = "outputs/final_config.json"


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


# ---- sequence generation -------------------------------------------------------

def sample_path(rng, shape, target, speed, jitter):
    """Constant-velocity path with small velocity noise that stays inside the frame."""
    h, w = shape
    for _ in range(500):
        angle = rng.uniform(0, 2 * math.pi)
        velocity = speed * np.array([math.cos(angle), math.sin(angle)])
        start = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        noise = rng.normal(0, VELOCITY_NOISE, size=(FRAMES, 2))
        noise[0] = 0
        velocities = velocity + np.cumsum(noise, axis=0)
        path = start + np.concatenate([[np.zeros(2)], np.cumsum(velocities[1:], axis=0)])
        if all(fits(shape, target, p + j, BORDER) for p, j in zip(path, jitter)):
            return path
    return None


def make_sequence(library, spec):
    """Deterministic SIMULATED sequence for spec = (speed_index, alpha_index, k, seed)."""
    backgrounds, targets = library
    si, ai, k, seed = spec
    speed, alpha = SPEEDS[si], ALPHAS[ai]
    names = sorted(backgrounds)
    order = np.random.default_rng([seed, si, ai]).permutation(len(names))
    rng = np.random.default_rng([seed, si, ai, k])
    jitter = rng.uniform(-JITTER, JITTER, size=(FRAMES, 2))
    two = rng.random() < TWO_TARGET_PROB

    # The k-th distinct background of this cell; skip backgrounds the path cannot fit.
    for offset in range(len(names)):
        name = names[order[(k + offset * SEQUENCES) % len(names)]]
        background = backgrounds[name]
        chosen = [targets[i] for i in rng.choice(len(targets), 2, replace=False)]
        paths = [sample_path(rng, background.shape, chosen[0], speed, jitter)]
        if paths[0] is None:
            continue
        if two:
            for _ in range(50):
                second = sample_path(rng, background.shape, chosen[1], speed, jitter)
                if second is not None and np.min(np.linalg.norm(second - paths[0], axis=1)) >= MIN_SEPARATION:
                    paths.append(second)
                    break
        break
    else:
        raise RuntimeError(f"No background fits spec {spec}")

    frames, masks = [], []
    truth = np.stack([p + jitter for p in paths], axis=1)          # (T, K, 2)
    for f in range(FRAMES):
        frame = shift_image(background, *jitter[f])
        mask = np.zeros(background.shape, dtype=bool)
        for target, position in zip(chosen, truth[f]):
            frame, m = insert(frame, target, position, alpha)
            mask |= m
        frames.append(add_noise(frame, TEMPORAL_NOISE, rng))
        masks.append(mask)
    meta = {"speed": speed, "alpha": alpha, "k": k, "seed": seed, "background": name,
            "targets": [t["source"] for t in chosen[:len(paths)]],
            "target_areas": [t["area"] for t in chosen[:len(paths)]], "n_targets": len(paths)}
    return frames, masks, truth, meta


def cache_path(spec):
    si, ai, k, seed = spec
    return CACHE / f"seq_s{SPEEDS[si]}_a{ALPHAS[ai]}_k{k}_seed{seed}.npz"


def detect_sequence(library, config, spec):
    """Run the frozen pipeline on every frame; cache centroids, areas and scores."""
    path = cache_path(spec)
    if path.exists():
        return load_detections(path)
    frames, masks, truth, meta = make_sequence(library, spec)
    samples = [(f"frame_{i:02d}", frame, mask) for i, (frame, mask) in enumerate(zip(frames, masks))]
    candidate_sets, scores = score_candidates(samples, config, workers=0)
    centroids = [c["components"]["centroids"] for c in candidate_sets]
    np.savez_compressed(
        path, truth=truth, meta=json.dumps(meta),
        frame_index=np.concatenate([np.full(len(c), i) for i, c in enumerate(centroids)]),
        centroids=np.concatenate(centroids).reshape(-1, 2),
        areas=np.concatenate([c["components"]["areas"] for c in candidate_sets]),
        scores=np.concatenate(scores))
    return load_detections(path)


def load_detections(path):
    data = np.load(path)
    index = data["frame_index"]
    per_frame = [(data["centroids"][index == f], data["areas"][index == f],
                  data["scores"][index == f]) for f in range(FRAMES)]
    return per_frame, data["truth"], json.loads(str(data["meta"]))


def evaluate(per_frame, truth, cutoff):
    detections = [c[s >= cutoff] for c, _, s in per_frame]
    tracks = run_tracker(detections)
    return sequence_metrics(truth, detections, tracks, TOL), detections, tracks


# ---- stages --------------------------------------------------------------------

def all_specs(seed=SEED):
    return [(si, ai, k, seed) for si in range(len(SPEEDS)) for ai in range(len(ALPHAS))
            for k in range(SEQUENCES)]


def stage_detect(library, config, specs):
    todo = [s for s in specs if not cache_path(s).exists()]
    log(f"Stage 1 (generate + detect): {len(specs) - len(todo)}/{len(specs)} sequences cached, "
        f"{len(todo)} to run")
    if not todo:
        return
    log(f"Estimated runtime: ~{len(todo) * FRAMES * 0.25 / 60:.0f} min "
        f"(~0.25 s/frame single process; refined after the first sequence)")
    start = time.time()
    for n, spec in enumerate(todo, 1):
        t0 = time.time()
        detect_sequence(library, config, spec)
        elapsed = time.time() - start
        log(f"  sequence {n}/{len(todo)} speed {SPEEDS[spec[0]]} alpha {ALPHAS[spec[1]]} "
            f"k {spec[2]} done in {time.time() - t0:.1f}s; ETA "
            f"{elapsed / n * (len(todo) - n) / 60:.1f} min")


def stage_metrics(specs):
    rows = []
    for spec in specs:
        per_frame, truth, meta = load_detections(cache_path(spec))
        candidates = np.mean([len(c) for c, _, _ in per_frame])
        for cutoff in CUTOFFS:
            m, _, _ = evaluate(per_frame, truth, cutoff)
            rows.append({"speed": meta["speed"], "alpha": meta["alpha"], "k": meta["k"],
                         "background": meta["background"], "n_targets": meta["n_targets"],
                         "cutoff": cutoff, "candidates_per_frame": candidates, **m})
    write_csv(rows, RESULTS)

    cells = []
    for speed in SPEEDS:
        for alpha in ALPHAS:
            for cutoff in CUTOFFS:
                group = [r for r in rows if r["speed"] == speed and r["alpha"] == alpha
                         and r["cutoff"] == cutoff]
                cell = {"speed": speed, "alpha": alpha, "cutoff": cutoff, "sequences": len(group)}
                for key in ("det_Pd", "det_false_per_frame", "track_Pd",
                            "false_track_frames_per_frame", "false_confirmed_tracks",
                            "frames_to_confirm", "continuity", "id_switches", "rmse"):
                    values = np.array([r[key] for r in group], dtype=float)
                    cell[key] = float(np.nanmean(values)) if np.isfinite(values).any() else math.nan
                cell["tracked_fraction"] = float(np.mean([r["tracked"] for r in group]))
                cells.append(cell)
    write_csv(cells, CELLS)
    log(f"Stage 2 (track + metrics): {len(rows)} rows -> {RESULTS}, {len(cells)} cells -> {CELLS}")
    return rows, cells


def stage_figure(cells):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    markers = {1.0: "o", 0.5: "s", 0.35: "^"}
    colors = {0.8: "#1f77b4", 0.5: "#ff7f0e", 0.25: "#2ca02c"}
    for c in cells:
        kw = dict(marker=markers[c["alpha"]], color=colors[c["cutoff"]], s=20 + 12 * c["speed"],
                  alpha=0.8, edgecolors="none")
        ax1.scatter(c["det_Pd"], c["track_Pd"], **kw)
        ax2.scatter(max(c["det_false_per_frame"], 1e-3),
                    max(c["false_track_frames_per_frame"], 1e-3), **kw)
    for ax in (ax1, ax2):
        lo, hi = (0, 1.02) if ax is ax1 else (1e-3, 200)
        ax.plot([lo, hi], [lo, hi], color="gray", linestyle=":", linewidth=1)
        ax.grid(True, alpha=0.3)
    ax1.set_xlabel("per-frame detector Pd")
    ax1.set_ylabel("confirmed-track Pd")
    ax1.set_title("Target coverage (each point = one speed/alpha/cutoff cell)", fontsize=9)
    ax2.set_xscale("log"), ax2.set_yscale("log")
    ax2.set_xlabel("false detections per frame (per-frame detector)")
    ax2.set_ylabel("false confirmed-track frames per frame")
    ax2.set_title("False alarms (values of 0 drawn at 1e-3)", fontsize=9)
    handles = [plt.Line2D([], [], color=col, marker="o", linestyle="", label=f"cutoff {c}")
               for c, col in colors.items()]
    handles += [plt.Line2D([], [], color="black", marker=m, linestyle="", label=f"alpha {a}")
                for a, m in markers.items()]
    ax2.legend(handles=handles, fontsize=8, loc="upper left")
    fig.suptitle("SIMULATED sequences: per-frame detector vs M-of-N tracker "
                 "(marker size = speed 0.5-4 px/frame)", fontsize=11)
    fig.tight_layout()
    path = FIGURES / "tracking_summary.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    log(f"Stage 3 (figure): {path}")


# ---- demos ---------------------------------------------------------------------

def render_demo(library, config, spec, cutoff, stem, caption):
    frames, _, truth, meta = make_sequence(library, spec)
    per_frame, cached_truth, _ = detect_sequence(library, config, spec)
    assert np.allclose(truth, cached_truth)
    metrics, detections, tracks = evaluate(per_frame, truth, cutoff)

    pts = truth.reshape(-1, 2)
    h, w = frames[0].shape
    x0, y0 = int(max(pts[:, 0].min() - 48, 0)), int(max(pts[:, 1].min() - 48, 0))
    x1, y1 = int(min(pts[:, 0].max() + 48, w)), int(min(pts[:, 1].max() + 48, h))
    scale = 3
    trails = {}
    rendered = []
    for f, frame in enumerate(frames):
        crop = cv2.resize(frame[y0:y1, x0:x1], None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_NEAREST)
        img = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        to_px = lambda p: (int(round((p[0] - x0 + 0.5) * scale)), int(round((p[1] - y0 + 0.5) * scale)))
        for d in detections[f]:
            if x0 <= d[0] < x1 and y0 <= d[1] < y1:
                cv2.circle(img, to_px(d), 9, (0, 0, 255), 1, cv2.LINE_AA)
        for tid, x, y, coasting in tracks[f]:
            trails.setdefault(tid, []).append(to_px((x, y)))
            pts_trail = np.array(trails[tid][-20:], dtype=np.int32)
            cv2.polylines(img, [pts_trail], False, (255, 255, 0), 1, cv2.LINE_AA)
            cv2.rectangle(img, (to_px((x, y))[0] - 12, to_px((x, y))[1] - 12),
                          (to_px((x, y))[0] + 12, to_px((x, y))[1] + 12),
                          (0, 200, 255) if coasting else (255, 255, 0), 1)
            cv2.putText(img, f"ID {tid}", (to_px((x, y))[0] + 14, to_px((x, y))[1] - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
        for p in truth[f]:
            c = to_px(p)
            cv2.drawMarker(img, c, (0, 255, 0), cv2.MARKER_CROSS, 10, 1)
        cv2.rectangle(img, (0, 0), (img.shape[1], 38), (0, 0, 0), -1)
        cv2.putText(img, f"SIMULATED sequence | {caption} | frame {f + 1}/{FRAMES}", (6, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "red o: detections  cyan box: confirmed track (orange = coasting)  "
                    "green +: truth", (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1,
                    cv2.LINE_AA)
        rendered.append(img)

    video = FIGURES / f"{stem}.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10,
                             (rendered[0].shape[1], rendered[0].shape[0]))
    for img in rendered:
        writer.write(img)
    writer.release()
    gif = FIGURES / f"{stem}.gif"
    try:
        from PIL import Image
        images = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in rendered]
        images[0].save(gif, save_all=True, append_images=images[1:], duration=100, loop=0)
    except ImportError:
        gif = None
    return rendered, metrics, meta, video, gif


def montage(rendered, path, title):
    keys = [0, 4, 12, 25, 42, FRAMES - 1]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, f in zip(axes.ravel(), keys):
        ax.imshow(cv2.cvtColor(rendered[f], cv2.COLOR_BGR2RGB))
        ax.set_title(f"frame {f + 1}", fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def stage_demos(library, config):
    outputs = {}
    # Main demo: first sequence (by k) of the speed-2 / alpha-0.5 cell whose target the
    # per-frame detector finds in >= half the frames at cutoff 0.5 (k=0, fixed in advance,
    # was never detected and is kept as a failure example). Fast/dim demo: k=0 as fixed.
    main_k = next(k for k in range(SEQUENCES)
                  if evaluate(*load_detections(cache_path((2, 1, k, SEED)))[:2], 0.5)[0]["det_Pd"] >= 0.5)
    demos = [
        ((2, 1, main_k, SEED), 0.5, "tracking_demo", f"speed 2 px/frame, alpha 0.5, cutoff 0.5 (k={main_k})"),
        ((2, 1, 0, SEED), 0.5, "tracking_demo_k0_undetected", "speed 2 px/frame, alpha 0.5, cutoff 0.5 (k=0)"),
        ((3, 2, 0, SEED), 0.5, "tracking_demo_fast_dim", "speed 4 px/frame, alpha 0.35, cutoff 0.5 (k=0)"),
    ]
    for spec, cutoff, stem, caption in demos:
        rendered, metrics, meta, video, gif = render_demo(library, config, spec, cutoff, stem, caption)
        montage(rendered, FIGURES / f"{stem.replace('demo', 'montage')}.png",
                f"SIMULATED sequence ({caption}); background {meta['background']}, "
                f"target from {meta['targets'][0]} ({meta['target_areas'][0]} px)")
        outputs[stem] = {"metrics": metrics, "meta": meta, "video": str(video), "gif": str(gif)}
        log(f"Demo {stem}: {caption}; det Pd {metrics['det_Pd']:.2f}, track Pd "
            f"{metrics['track_Pd']:.2f}, continuity {metrics['continuity']:.2f}, ID switches "
            f"{metrics['id_switches']}, first confirmation frame {metrics['frames_to_confirm']}, "
            f"false confirmed tracks {metrics['false_confirmed_tracks']} -> {video}, {gif}")
    (Path("outputs/metrics") / "tracking_demos.json").write_text(
        json.dumps(outputs, indent=2, default=float), encoding="utf-8")


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    log("Loading val library (inpainted backgrounds, targets <= 150 px)")
    library = val_library(load_split("val"))
    config = load_config(CONFIG_PATH)
    log(f"Tracker config: {TRACKER}")

    if args.sanity:
        specs = [(2, 1, 0, s) for s in SANITY_SEEDS]
        stage_detect(library, config, specs)
        for spec in specs:
            per_frame, truth, meta = load_detections(cache_path(spec))
            for cutoff in CUTOFFS:
                m, _, _ = evaluate(per_frame, truth, cutoff)
                log(f"sanity seed {spec[3]} cutoff {cutoff}: " + ", ".join(
                    f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in m.items()))
        return

    specs = all_specs()
    stage_detect(library, config, specs)
    if not (RESULTS.exists() and CELLS.exists()):
        _, cells = stage_metrics(specs)
        stage_figure(cells)
    else:
        log(f"Stages 2-3 already done ({RESULTS}, {CELLS}); delete them to recompute")
    stage_demos(library, config)
    log("Done")


if __name__ == "__main__":
    main()
