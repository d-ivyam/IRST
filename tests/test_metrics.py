import numpy as np

from src.evaluation import iou_counts, pd_fa_counts, pd_overlap_counts


def make_gt():
    gt = np.zeros((50, 50), dtype=bool)
    gt[20:23, 20:23] = True  # 3x3 target
    return gt


def test_iou_perfect():
    gt = make_gt()
    assert iou_counts(gt, gt) == (9, 9)


def test_iou_partial():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[20:23, 20:21] = True  # 3 pixels inside the target
    assert iou_counts(pred, gt) == (3, 9)


def test_iou_empty_prediction():
    gt = make_gt()
    assert iou_counts(np.zeros_like(gt), gt) == (0, 9)


def test_pd_fa_perfect():
    gt = make_gt()
    assert pd_fa_counts(gt, gt) == (1, 1, 0, 2500)


def test_pd_fa_miss_with_false_alarm():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[40:42, 40:42] = True  # far from the target, 4 pixels
    assert pd_fa_counts(pred, gt) == (0, 1, 4, 2500)


def test_pd_fa_empty_prediction():
    gt = make_gt()
    assert pd_fa_counts(np.zeros_like(gt), gt) == (0, 1, 0, 2500)


def test_pd_fa_offset_within_distance():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[21:24, 22:25] = True  # centroid shifted by ~1.4 px
    assert pd_fa_counts(pred, gt, max_distance=3.0)[:3] == (1, 1, 0)


def test_pd_fa_offset_beyond_distance():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[30:33, 30:33] = True  # centroid ~12.7 px away
    assert pd_fa_counts(pred, gt, max_distance=3.0)[:3] == (0, 1, 9)


def test_pd_fa_one_prediction_cannot_match_two_targets():
    gt = np.zeros((50, 50), dtype=bool)
    gt[10:13, 10:13] = True
    gt[10:13, 14:17] = True  # two targets, 4 px apart
    pred = np.zeros_like(gt)
    pred[10:13, 12:15] = True  # one blob between them
    detected, total, _, _ = pd_fa_counts(pred, gt, max_distance=3.0)
    assert total == 2
    assert detected == 1


def test_overlap_detects_large_merged_blob_that_centroid_misses():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[20:40, 20:40] = True  # big blob touching the target corner
    assert pd_overlap_counts(pred, gt) == (1, 1)
    assert pd_fa_counts(pred, gt, max_distance=3.0)[0] == 0


def test_overlap_miss():
    gt = make_gt()
    pred = np.zeros_like(gt)
    pred[40:42, 40:42] = True
    assert pd_overlap_counts(pred, gt) == (0, 1)
    