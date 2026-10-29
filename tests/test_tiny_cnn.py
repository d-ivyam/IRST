import numpy as np
import pytest

from src.tiny_cnn import TinyCNN, dihedral, extract_patches, weighted_bce


def test_extract_patches_centre_and_normalization():
    image = np.full((20, 20), 10, dtype=np.uint8)
    image[3, 2] = 200                     # near the border -> reflect padding
    patches = extract_patches(image, np.array([[2.0, 3.0]]), size=32)
    assert patches.shape == (1, 32, 32)
    assert patches[0, 16, 16] == patches.max()
    assert abs(patches.mean()) < 1e-5

    flat = extract_patches(np.full((20, 20), 7, dtype=np.uint8), np.array([[10.0, 10.0]]))
    assert np.all(flat == 0)              # std floor avoids division by zero


def test_dihedral_keeps_shape():
    patches = np.arange(2 * 32 * 32, dtype=np.float32).reshape(2, 32, 32)
    assert dihedral(patches, 1, True).shape == patches.shape


def test_parameter_count_under_50k():
    assert TinyCNN().n_params < 50_000
    assert TinyCNN(n_features=23).n_params < 50_000


@pytest.mark.parametrize("n_features", [0, 3])
def test_gradients_match_numerical(n_features):
    rng = np.random.default_rng(0)
    model = TinyCNN(n_features=n_features, seed=1)
    for key in model.params:
        model.params[key] = model.params[key].astype(np.float64)
    patches = rng.normal(size=(3, 32, 32))
    features = rng.normal(size=(3, n_features)) if n_features else None
    y = np.array([1.0, 0.0, 1.0])
    w = np.array([1.0, 2.0, 0.5])

    logits, cache = model.forward(patches, features)
    _, dlogits = weighted_bce(logits, y, w)
    grads = model.backward(dlogits.astype(np.float64), cache)

    eps = 1e-5
    for key in ("W0", "b1", "W2", "Wd", "bo"):
        param = model.params[key]
        index = tuple(rng.integers(0, s) for s in param.shape)
        original = param[index]
        param[index] = original + eps
        plus, _ = weighted_bce(model.forward(patches, features)[0], y, w)
        param[index] = original - eps
        minus, _ = weighted_bce(model.forward(patches, features)[0], y, w)
        param[index] = original
        numerical = (plus - minus) / (2 * eps)
        assert grads[key][index] == pytest.approx(numerical, rel=1e-3, abs=1e-6)


def test_save_load_roundtrip(tmp_path):
    model = TinyCNN(n_features=2, seed=3)
    patches = np.random.default_rng(0).normal(size=(4, 32, 32)).astype(np.float32)
    features = np.ones((4, 2), dtype=np.float32)
    path = tmp_path / "cnn.npz"
    model.save(path, extra={"cutoff": 0.5})
    loaded = TinyCNN.load(path)
    assert np.allclose(loaded.predict_proba(patches, features),
                       model.predict_proba(patches, features))
    assert loaded.extra["cutoff"] == 0.5
