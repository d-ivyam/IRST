import numpy as np

from src.components import extract_components
from src.diagnostics import (
    CENTROID_OFF, NEVER_CANDIDATE, REJECTED, classify_targets, false_alarm_ids,
)


def make_case():
    gt = np.zeros((60, 60), dtype=bool)
    gt[10:13, 10:13] = True     # t0: detected (kept candidate on it)
    gt[10:13, 40:43] = True     # t1: candidate on it, rejected
    gt[40:43, 10:13] = True     # t2: overlapped by a long blob whose centroid is far away
    gt[40:43, 40:43] = True     # t3: nothing there
    prediction = np.zeros_like(gt)
    prediction[10:13, 10:13] = True
    prediction[10:13, 40:43] = True
    prediction[41, 10:30] = True
    prediction[55:57, 25:27] = True   # false alarm, kept
    return extract_components(prediction, gt)


def scores_for(components, mapping):
    """mapping: (x, y) point inside a component -> score."""
    scores = np.zeros(len(components["areas"]))
    for (x, y), value in mapping.items():
        scores[components["labels"][y, x] - 1] = value
    return scores


def test_classify_targets_assigns_each_cause():
    components = make_case()
    scores = scores_for(components, {(11, 11): 0.95, (41, 11): 0.3,
                                     (20, 41): 0.9, (25, 55): 0.85})
    result, _ = classify_targets(components, scores, 0.8)
    by_target = {r["target"]: r for r in result}
    gt_order = components["gt_centroids"]

    def target_at(x, y):
        return int(np.argmin(np.linalg.norm(gt_order - [x, y], axis=1)))

    assert by_target[target_at(11, 11)]["detected"]
    assert by_target[target_at(41, 11)]["cause"] == REJECTED
    assert by_target[target_at(41, 11)]["near_score"] == 0.3
    assert by_target[target_at(11, 41)]["cause"] == CENTROID_OFF
    assert by_target[target_at(41, 41)]["cause"] == NEVER_CANDIDATE


def test_false_alarm_ids_are_unmatched_kept_components():
    components = make_case()
    scores = scores_for(components, {(11, 11): 0.95, (41, 11): 0.3,
                                     (20, 41): 0.9, (25, 55): 0.85})
    ids = false_alarm_ids(components, scores, 0.8)
    labels = components["labels"]
    assert sorted(ids.tolist()) == sorted([labels[41, 20] - 1, labels[55, 25] - 1])
