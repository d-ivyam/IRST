"""Post-hoc diagnostics: why a target was missed, which components are false alarms."""

import numpy as np

from src.components import match_pairs


NEVER_CANDIDATE = "never a candidate"
REJECTED = "rejected by classifier"
CENTROID_OFF = "centroid off > 3 px"
MATCH_CONFLICT = "matching conflict"
CAUSES = (NEVER_CANDIDATE, REJECTED, CENTROID_OFF, MATCH_CONFLICT)


def classify_targets(components, scores, cutoff, max_distance=3.0):
    """Per-target outcome at a cutoff.

    For each GT target (order of components["gt_centroids"]):
      detected  - matched by the evaluation rule (one-to-one, centroid <= 3 px)
      cause     - None if detected, else
                  'rejected by classifier': a candidate centroid is within 3 px but
                      every such candidate scores below the cutoff;
                  'matching conflict': a kept candidate is within 3 px but the
                      one-to-one matching gave it to another target;
                  'centroid off > 3 px': candidates overlap the target but none has
                      its centroid within 3 px (merged / fragmented blob);
                  'never a candidate': no candidate overlaps it.
      near_score  - best score among candidates within 3 px (NaN if none)
      overlap_ids - candidate indices overlapping the target
    """
    scores = np.asarray(scores, dtype=float)
    centroids = components["centroids"]
    keep = scores >= cutoff
    kept_index = np.flatnonzero(keep)
    _, detected = match_pairs(centroids[keep], components["gt_centroids"], max_distance)

    overlapping = {}
    for index, targets in enumerate(components["overlaps"]):
        for t in targets:
            overlapping.setdefault(int(t), []).append(index)

    out = []
    for t, centre in enumerate(components["gt_centroids"]):
        distances = (np.linalg.norm(centroids - centre, axis=1)
                     if len(centroids) else np.empty(0))
        near = np.flatnonzero(distances <= max_distance)
        overlap_ids = overlapping.get(t, [])
        if detected[t]:
            cause = None
        elif len(near):
            cause = MATCH_CONFLICT if keep[near].any() else REJECTED
        elif overlap_ids:
            cause = CENTROID_OFF
        else:
            cause = NEVER_CANDIDATE
        out.append({
            "target": t, "detected": bool(detected[t]), "cause": cause,
            "near_score": float(scores[near].max()) if len(near) else float("nan"),
            "overlap_ids": overlap_ids,
        })
    return out, kept_index


def false_alarm_ids(components, scores, cutoff, max_distance=3.0):
    """Indices of kept components not matched to any target (the Fa pixels)."""
    keep = np.asarray(scores) >= cutoff
    kept_index = np.flatnonzero(keep)
    matched, _ = match_pairs(components["centroids"][keep], components["gt_centroids"],
                             max_distance)
    return kept_index[~matched]
