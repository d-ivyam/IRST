import itertools

import numpy as np
import pytest

from src.tracking import Tracker, hungarian, run_tracker, sequence_metrics


def line(T=20, start=(20.0, 30.0), velocity=(2.0, 1.0)):
    return np.array([[start[0] + velocity[0] * t, start[1] + velocity[1] * t]
                     for t in range(T)])


@pytest.mark.parametrize("shape", [(3, 3), (2, 5), (5, 2), (4, 4)])
def test_hungarian_matches_brute_force(shape):
    rng = np.random.default_rng(sum(shape))
    for _ in range(20):
        cost = rng.random(shape) * 10
        pairs = hungarian(cost)
        best = min(
            sum(cost[r, c] for r, c in zip(rows, cols))
            for rows in itertools.permutations(range(shape[0]), min(shape))
            for cols in itertools.permutations(range(shape[1]), min(shape))
        ) if max(shape) <= 5 else None
        assert len(pairs) == min(shape)
        assert sum(cost[r, c] for r, c in pairs) == pytest.approx(best)


def test_straight_line_confirms_in_three_frames_without_id_switch():
    path = line()
    tracks = run_tracker([p[None] for p in path])
    assert tracks[0] == [] and tracks[1] == []
    assert len(tracks[2]) == 1                       # confirmed at the 3rd hit
    ids = {t[0] for frame in tracks[2:] for t in frame}
    assert ids == {1}
    m = sequence_metrics(path[:, None, :], [p[None] for p in path], tracks)
    assert m["frames_to_confirm"] == 2 and m["id_switches"] == 0
    assert m["false_confirmed_tracks"] == 0


def test_isolated_random_false_detections_do_not_confirm():
    rng = np.random.default_rng(0)
    frames = [rng.uniform(0, 400, size=(5, 2)) for _ in range(60)]
    tracks = run_tracker(frames)
    assert all(len(f) == 0 for f in tracks)


def test_two_frame_gap_is_coasted_without_new_id():
    path = line(T=20)
    frames = [p[None] for p in path]
    frames[8] = np.empty((0, 2))
    frames[9] = np.empty((0, 2))
    tracks = run_tracker(frames)
    ids = {t[0] for frame in tracks[2:] for t in frame}
    assert ids == {1}
    assert len(tracks[8]) == 1 and tracks[8][0][3]          # coasting, still reported
    m = sequence_metrics(path[:, None, :], frames, tracks)
    assert m["id_switches"] == 0 and m["continuity"] == 1.0


def test_two_separated_targets_keep_distinct_ids():
    a, b = line(start=(20, 20)), line(start=(20, 120), velocity=(1.5, -0.5))
    frames = [np.stack([p, q]) for p, q in zip(a, b)]
    tracks = run_tracker(frames)
    for frame in tracks[2:]:
        assert sorted(t[0] for t in frame) == [1, 2]
    m = sequence_metrics(np.stack([a, b], axis=1), frames, tracks)
    assert m["track_Pd"] > 0.85 and m["id_switches"] == 0


def test_tracker_follows_noisy_detections():
    rng = np.random.default_rng(1)
    path = line(T=40, velocity=(4.0, 0.0))
    frames = [(p + rng.uniform(-1.5, 1.5, 2))[None] for p in path]
    m = sequence_metrics(path[:, None, :], frames, run_tracker(frames))
    assert m["tracked"] and m["id_switches"] == 0 and m["rmse"] < 2.0


def test_motion_gate_hides_static_tracks_and_keeps_movers():
    static = [np.array([[50.0, 50.0]]) for _ in range(30)]
    moving = [p[None] for p in line(T=30, velocity=(1.0, 0.0))]
    gate = {"motion_gate_px": 2.0}
    assert any(run_tracker(static)[10:])                       # confirmed without the gate
    assert not any(run_tracker(static, gate))                  # never reported with it
    gated = run_tracker(moving, gate)
    assert all(len(f) == 1 for f in gated[5:])                 # 1 px/frame passes after a few frames
    assert run_tracker(moving) == run_tracker(moving, {"motion_gate_px": None})
