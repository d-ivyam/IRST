import numpy as np
import pytest

from src.bootstrap import (
    bootstrap_weights, fa_at_pd_per_resample, percentile_interval, pooled_rate,
)
from src.curves import fa_at_pd


def test_weights_are_deterministic_and_sum_to_n():
    a = bootstrap_weights(7, 50, seed=3)
    assert a.shape == (50, 7) and (a.sum(axis=1) == 7).all()
    assert (a == bootstrap_weights(7, 50, seed=3)).all()
    assert not (a == bootstrap_weights(7, 50, seed=4)).all()


def test_unit_weights_give_the_pooled_rate():
    detected, targets = np.array([1, 0, 2]), np.array([1, 1, 2])
    ones = np.ones((1, 3), dtype=int)
    assert pooled_rate(ones, detected, targets)[0] == pytest.approx(3 / 4)
    # duplicated image counts twice
    assert pooled_rate(np.array([[2, 1, 0]]), detected, targets)[0] == pytest.approx(2 / 3)
    fa, pixels = np.array([10, 0, 5]), np.array([100, 100, 100])
    assert pooled_rate(ones, fa, pixels, 1e6)[0] == pytest.approx(15 / 300 * 1e6)


def test_pooled_rate_on_sweeps_and_fa_at_pd_match_direct_computation():
    rng = np.random.default_rng(0)
    targets = rng.integers(1, 3, size=(20, 1)) * np.ones((1, 6), dtype=int)
    detected = np.minimum(targets, rng.integers(0, 3, size=(20, 6)).cumsum(axis=1))
    fa = rng.integers(0, 50, size=(20, 6)).cumsum(axis=1)
    pixels = np.full((20, 6), 1000)
    w = bootstrap_weights(20, 5, seed=1)
    pd, far = pooled_rate(w, detected, targets), pooled_rate(w, fa, pixels, 1e6)
    for i in range(5):
        direct_pd = (w[i] @ detected) / (w[i] @ targets)
        assert pd[i] == pytest.approx(direct_pd)
        expected = fa_at_pd(direct_pd, (w[i] @ fa) / (w[i] @ pixels) * 1e6, 0.5)
        got = fa_at_pd_per_resample(pd[i:i + 1], far[i:i + 1], 0.5)[0]
        assert got == pytest.approx(expected, nan_ok=True)


def test_percentile_interval_ignores_nan():
    values = np.concatenate([np.arange(1001, dtype=float), [np.nan] * 10])
    low, high = percentile_interval(values)
    assert low == pytest.approx(25.0) and high == pytest.approx(975.0)
