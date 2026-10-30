import numpy as np
import pytest

from src.synthetic import (
    add_noise, blur_target, downscale, extract_targets, fits, inpaint_background, insert,
    render_deviation,
)


def scene(seed=0):
    rng = np.random.default_rng(seed)
    image = np.clip(80 + rng.normal(0, 3, (60, 70)), 0, 255).astype(np.uint8)
    mask = np.zeros(image.shape, dtype=bool)
    mask[29:32, 33:36] = True
    image[29:32, 33:36] = 180
    image[30, 34] = 220
    return image, mask


def library():
    image, mask = scene()
    background = inpaint_background(image, mask)
    return image, mask, background, extract_targets(image, mask, background, "s")


def test_inpainting_removes_target():
    image, mask, background, _ = library()
    assert background[mask].mean() < 100 < image[mask].mean()


def test_alpha_zero_returns_background():
    _, _, background, targets = library()
    out, gt = insert(background, targets[0], (20.3, 15.7), alpha=0.0)
    assert np.array_equal(out, background)
    assert gt.any()


def test_subpixel_insertion_preserves_total_deviation():
    _, _, background, targets = library()
    t = targets[0]
    total = float((t["deviation"] * t["soft"]).sum())
    for centre in [(20.0, 15.0), (20.3, 15.7), (40.5, 40.25)]:
        field = render_deviation(background.shape, t, centre)
        assert field.sum() == pytest.approx(total, rel=0.05)


def test_reinsertion_reproduces_original_target_intensity():
    image, mask, background, targets = library()
    t = targets[0]
    out, gt = insert(background, t, t["origin"], alpha=1.0)
    assert np.array_equal(gt, mask)
    assert out[mask].mean() == pytest.approx(image[mask].mean(), abs=2.0)


def test_degradations():
    rng = np.random.default_rng(0)
    image, mask, background, targets = library()
    noisy = add_noise(background, 4, rng)
    assert 3 < (noisy.astype(float) - background).std() < 5
    blurred = blur_target(targets[0], 1.4)
    assert blurred["deviation"].sum() == pytest.approx(
        (targets[0]["deviation"] * targets[0]["soft"]).sum(), rel=0.02)
    small, small_mask = downscale(image, mask, 0.5)
    assert small.shape == (30, 35) and small_mask.sum() >= 1
    assert not fits(image.shape, targets[0], (1.0, 1.0)) and fits(image.shape, targets[0], (30, 30))
