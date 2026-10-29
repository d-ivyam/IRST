from pathlib import Path
import random

IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXCLUDED_IMAGES = {"misc_111.png"}

SEED = 42
TRAIN_FRACTION = 0.5
VAL_FRACTION = 0.2  # the remaining 0.3 is the test set


def main():
    masks = set()
    for path in MASK_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith("."):
            continue
        stem = path.stem.lower()
        if stem.endswith("_pixels0"):
            stem = stem[: -len("_pixels0")]
        masks.add(stem)

    names = []
    for path in sorted(IMAGE_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith("."):
            continue
        if path.name.lower() in EXCLUDED_IMAGES:
            continue
        if path.stem.lower() in masks:
            names.append(path.name)

    random.Random(SEED).shuffle(names)

    n_train = int(len(names) * TRAIN_FRACTION)
    n_val = int(len(names) * VAL_FRACTION)

    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }

    for split_name, split_names in splits.items():
        path = OUTPUT_DIR / f"{split_name}.txt"
        path.write_text("\n".join(sorted(split_names)) + "\n", encoding="utf-8")
        print(f"{split_name:5s}: {len(split_names)} images -> {path.resolve()}")

    assert len(set(sum(splits.values(), []))) == len(names), "Split overlap!"


if __name__ == "__main__":
    main()