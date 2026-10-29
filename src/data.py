"""SIRST image/mask loading restricted to the development splits."""

from pathlib import Path

import cv2
import numpy as np


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
SPLIT_DIR = Path("outputs/splits")

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Images excluded permanently (image and mask dimensions differ).
EXCLUDED_IMAGES = {"misc_111.png"}

DEV_SPLITS = ("train", "val")


def split_names(split: str, allow_test: bool = False) -> set:
    """Lowercase image names listed in outputs/splits/<split>.txt.

    The test split is refused unless allow_test is True; only
    final_test.py passes it.
    """
    if split == "test" and not allow_test:
        raise ValueError("The test split is reserved for final_test.py.")
    if split not in DEV_SPLITS + ("test",):
        raise ValueError(f"Unknown split: {split}")

    path = SPLIT_DIR / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run make_splits.py first.")
    names = path.read_text(encoding="utf-8").splitlines()
    return {name.strip().lower() for name in names if name.strip()}


def find_pairs(names: set) -> list:
    """Return sorted (image_path, mask_path) pairs for the given image names."""
    masks = {}
    for path in MASK_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith("."):
            continue
        stem = path.stem.lower()
        if stem.endswith("_pixels0"):
            stem = stem[: -len("_pixels0")]
        masks[stem] = path

    pairs = []
    for image_path in sorted(IMAGE_DIR.iterdir()):
        name = image_path.name.lower()
        if name in EXCLUDED_IMAGES or name not in names:
            continue
        mask_path = masks.get(image_path.stem.lower())
        if mask_path is not None:
            pairs.append((image_path, mask_path))

    if len(pairs) != len(names - EXCLUDED_IMAGES):
        raise RuntimeError(
            f"Split lists {len(names)} images but {len(pairs)} pairs were found."
        )
    return pairs


def load_pair(image_path: Path, mask_path: Path) -> tuple:
    """Return (uint8 grayscale image, bool mask); masks are never resized."""
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise RuntimeError(f"Could not read {image_path.name}")
    if image.shape != mask.shape:
        raise RuntimeError(f"Image/mask size mismatch: {image_path.name}")
    return image, mask > 0


def load_images(split: str, allow_test: bool = False) -> list:
    """Return (name, grayscale image) for a split; masks are not read.

    Used by the similarity diagnostic, the only place test images may be
    read after the final test run.
    """
    pairs = find_pairs(split_names(split, allow_test=allow_test))
    images = []
    for image_path, _ in pairs:
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise RuntimeError(f"Could not read {image_path.name}")
        images.append((image_path.name, image))
    return images


def load_split(split: str, allow_test: bool = False) -> list:
    """Return a list of (name, image, mask) for a split."""
    pairs = find_pairs(split_names(split, allow_test=allow_test))
    return [(image_path.name, *load_pair(image_path, mask_path))
            for image_path, mask_path in pairs]
