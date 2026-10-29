import numpy as np

from src.components import extract_components
from src.features import FEATURE_NAMES, component_features, labels_for
from src.gbm import HistGBM


def test_gbm_learns_simple_rule(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 3))
    y = ((X[:, 0] > 0.3) & (X[:, 1] < 0.5)).astype(float)

    model = HistGBM(n_estimators=100, learning_rate=0.2, max_depth=3).fit(X, y)
    accuracy = np.mean((model.predict_proba(X) > 0.5) == y)
    assert accuracy > 0.97

    path = tmp_path / "model.json"
    model.save(path)
    loaded = HistGBM.load(path)
    assert np.allclose(loaded.predict_proba(X), model.predict_proba(X))


def test_gbm_early_stopping_truncates():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 2))
    y = (rng.random(500) > 0.5).astype(float)  # pure noise
    model = HistGBM(n_estimators=300, learning_rate=0.3).fit(
        X[:400], y[:400], X_val=X[400:], y_val=y[400:], patience=10)
    assert len(model.trees) < 300


def test_features_and_labels():
    image = np.full((40, 40), 50, dtype=np.uint8)
    image[10:13, 10:13] = 200      # target
    image[30, 5:15] = 120          # elongated clutter
    mask = np.zeros_like(image, dtype=bool)
    mask[10:13, 10:13] = True

    scores = image.astype(np.float32) - 50
    components = extract_components(scores > 10, mask)
    X = component_features(image, scores, components)
    y = labels_for(components)

    assert X.shape == (2, len(FEATURE_NAMES))
    assert np.isfinite(X).all()
    target = int(np.flatnonzero(y)[0])
    assert y.sum() == 1
    col = FEATURE_NAMES.index
    assert X[target, col("area")] == 9
    assert X[target, col("mean_minus_ring")] == 150
    assert X[target, col("score_rank_in_image")] == 0
    assert X[1 - target, col("eccentricity")] > X[target, col("eccentricity")]


def test_operating_point_and_weights():
    from src.rejector import balanced_weights, cutoff_grid, operating_point

    rows = [
        {"threshold": 0.2, "Pd": 0.97, "Fa_x1e6": 500.0},
        {"threshold": 0.5, "Pd": 0.95, "Fa_x1e6": 200.0},
        {"threshold": 0.8, "Pd": 0.90, "Fa_x1e6": 50.0},
    ]
    assert operating_point(rows, 0.95)["threshold"] == 0.5
    assert operating_point(rows, 0.99) is None

    y = np.array([1.0, 0, 0, 0])
    w = balanced_weights(y)
    assert w[y > 0].sum() == w[y == 0].sum()

    grid = cutoff_grid(np.array([0.001, 0.002, 0.9]))
    assert grid[0] == 0.0 and grid[-1] == 1.0 and np.all(np.diff(grid) > 0)


def test_finalize_cutoff_rule_uses_margin_and_middle_of_ties():
    from finalize import choose_cutoff

    rows = [
        {"threshold": 0.1, "Pd": 0.97, "Fa_x1e6": 90.0},
        {"threshold": 0.2, "Pd": 0.964, "Fa_x1e6": 30.0},
        {"threshold": 0.3, "Pd": 0.964, "Fa_x1e6": 30.0},
        {"threshold": 0.4, "Pd": 0.964, "Fa_x1e6": 30.0},
        {"threshold": 0.5, "Pd": 0.955, "Fa_x1e6": 10.0},   # below the 0.96 margin
    ]
    cutoff, tied = choose_cutoff(rows)
    assert tied == [0.2, 0.3, 0.4]
    assert cutoff == 0.3
