import numpy as np
import pytest

from src.similarity import ncc_matrix, nearest, thumbnail_vector


def test_ncc_identical_shifted_and_scaled_images():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 200, size=(128, 160)).astype(np.uint8)
    brighter = np.clip(image.astype(int) + 30, 0, 255).astype(np.uint8)
    a, b = thumbnail_vector(image), thumbnail_vector(brighter)
    assert ncc_matrix(a[None], b[None])[0, 0] == pytest.approx(1.0, abs=1e-4)

    inverted = (255 - image).astype(np.uint8)
    c = thumbnail_vector(inverted)
    assert ncc_matrix(a[None], c[None])[0, 0] == pytest.approx(-1.0, abs=1e-4)


def test_flat_image_does_not_divide_by_zero():
    v = thumbnail_vector(np.full((50, 50), 9, dtype=np.uint8))
    assert np.all(v == 0)


def test_nearest_excludes_self():
    s = np.array([[1.0, 0.3, 0.8],
                  [0.3, 1.0, 0.1],
                  [0.8, 0.1, 1.0]])
    index, value = nearest(s, exclude_self=True)
    assert index.tolist() == [2, 0, 0]
    assert value.tolist() == [0.8, 0.3, 0.8]
    with pytest.raises(ValueError):
        nearest(s[:2], exclude_self=True)
