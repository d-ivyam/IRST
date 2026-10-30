import math

import numpy as np
import pytest

from src.components import extract_components, image_counts, summarize_counts
from src.curves import fa_at_pd
from src.data import split_names
from src.detector import (
    calculate_multiscale_ring_contrast,
    calculate_ring_contrast,
    calculate_ring_difference,
    calculate_tophat,
)
from src.evaluation import iou_counts, pd_fa_counts, pd_overlap_counts


def flat_with_pixel():
    image = np.full((50, 50), 100, dtype=np.uint8)
    image[25, 25] = 200
    return image


# ---- detector -------------------------------------------------------------

@pytest.mark.parametrize("function", [
    calculate_ring_contrast, calculate_ring_difference,
    calculate_multiscale_ring_contrast, calculate_tophat,
])
def test_flat_image_is_zero(function):
    image = np.full((50, 50), 100, dtype=np.uint8)
    assert np.all(function(image) == 0)


@pytest.mark.parametrize("function", [
    calculate_ring_contrast, calculate_ring_difference,
    calculate_multiscale_ring_contrast, calculate_tophat,
])
def test_bright_pixel_only_positive_at_pixel(function):
    result = function(flat_with_pixel())
    assert result[25, 25] > 0
    result[25, 25] = 0
    assert np.all(result == 0)


def test_ring_excludes_target_from_background():
    # 3x3 blob of 200 on a flat 100 background: the ring (15, 5) sees only
    # background at the blob centre, so contrast = 100 / min_std.
    image = np.full((50, 50), 100, dtype=np.uint8)
    image[24:27, 24:27] = 200
    assert calculate_ring_contrast(image, 15, 5, 2.0)[25, 25] == pytest.approx(50.0)
    assert calculate_ring_difference(image, 15, 5)[25, 25] == pytest.approx(100.0)


def test_ring_rejects_bad_sizes():
    image = np.zeros((20, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        calculate_ring_contrast(image, 5, 5)
    with pytest.raises(ValueError):
        calculate_ring_contrast(image, 15, 4)


# ---- component evaluator matches src.evaluation ---------------------------

def random_case(seed):
    rng = np.random.default_rng(seed)
    prediction = rng.random((60, 60)) > 0.93
    gt = np.zeros((60, 60), dtype=bool)
    for _ in range(rng.integers(1, 4)):
        y, x = rng.integers(3, 55, size=2)
        gt[y:y + rng.integers(1, 4), x:x + rng.integers(1, 4)] = True
        prediction[y:y + 2, x:x + 2] |= rng.random() > 0.3
    return prediction, gt


@pytest.mark.parametrize("seed", range(20))
def test_component_counts_match_reference(seed):
    prediction, gt = random_case(seed)
    counts = image_counts(extract_components(prediction, gt))

    inter, union = iou_counts(prediction, gt)
    detected, targets, fa_pixels, pixels = pd_fa_counts(prediction, gt)
    detected_overlap, _ = pd_overlap_counts(prediction, gt)

    assert (counts["inter"], counts["union"]) == (inter, union)
    assert (counts["detected"], counts["targets"]) == (detected, targets)
    assert (counts["fa_pixels"], counts["pixels"]) == (fa_pixels, pixels)
    assert counts["detected_overlap"] == detected_overlap


@pytest.mark.parametrize("seed", range(10))
def test_component_keep_matches_filtered_mask(seed):
    prediction, gt = random_case(seed)
    components = extract_components(prediction, gt)
    keep = components["areas"] >= 2

    filtered = np.isin(components["labels"], np.flatnonzero(keep) + 1)
    reference = image_counts(extract_components(filtered, gt))
    assert image_counts(components, keep) == reference


def test_summarize_counts_pd_fa():
    gt = np.zeros((50, 50), dtype=bool)
    gt[20:23, 20:23] = True
    prediction = gt.copy()
    prediction[40:42, 40:42] = True
    result = summarize_counts([image_counts(extract_components(prediction, gt))])
    assert result["Pd"] == 1.0
    assert result["Fa_x1e6"] == pytest.approx(4 / 2500 * 1e6)


# ---- curves ---------------------------------------------------------------

def test_fa_at_pd_interpolates():
    # thresholds high -> low: (Pd 0.8, Fa 100), (Pd 1.0, Fa 300)
    assert fa_at_pd([0.8, 1.0], [100, 300], 0.9) == pytest.approx(200)


def test_fa_at_pd_not_reached_and_already_reached():
    assert math.isnan(fa_at_pd([0.5, 0.6], [10, 20], 0.9))
    assert fa_at_pd([0.95, 0.99], [10, 20], 0.9) == 10


def test_fa_at_pd_uses_first_crossing_when_not_monotonic():
    pd = [0.80, 0.96, 0.93, 0.97]
    fa = [100, 200, 300, 400]
    assert fa_at_pd(pd, fa, 0.95) == pytest.approx(100 + (0.15 / 0.16) * 100)


# ---- data -----------------------------------------------------------------

def test_test_split_is_refused():
    with pytest.raises(ValueError):
        split_names("test")


def test_match_pairs_reports_detected_targets():
    from src.components import match_pairs

    centroids = np.array([[10.0, 10.0], [30.0, 30.0]])
    gt_centroids = np.array([[11.0, 10.0], [50.0, 50.0]])
    matched, detected = match_pairs(centroids, gt_centroids)
    assert matched.tolist() == [True, False]
    assert detected.tolist() == [True, False]


def test_pipeline_rejects_unknown_rejector(tmp_path):
    import json
    from src.pipeline import load_config

    path = tmp_path / "config.json"
    path.write_text(json.dumps({"rejector": "svm"}))
    with pytest.raises(ValueError):
        load_config(path)


def test_contiguous_ranges():
    from src.curves import contiguous_ranges

    x = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    assert contiguous_ranges(x, [1, 1, 0, 1, 1, 1]) == [(0.0, 0.1), (0.3, 0.5)]
    assert contiguous_ranges(x, [0] * 6) == []
    assert contiguous_ranges(x, [0, 0, 0, 0, 0, 1]) == [(0.5, 0.5)]
