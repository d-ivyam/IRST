"""Rebuild the seed-42 split exactly as make_splits.py does (same listing, filters,
shuffle and fractions), but write to outputs/rerun_<date>/splits/ and compare with
the stored outputs/splits/*.txt. make_splits.py itself is not run (it would
overwrite outputs/splits/)."""
from pathlib import Path
import random, sys, time
import cv2

sys.path.insert(0, ".")
import make_splits as ms

OUT = Path("outputs/rerun_2026-11-24/splits")
OUT.mkdir(parents=True, exist_ok=True)
print(time.strftime("[%Y-%m-%d %H:%M:%S]"), "Step 2: split check")

masks = set()
for path in ms.MASK_DIR.iterdir():
    if not path.is_file() or path.suffix.lower() not in ms.EXTENSIONS or path.name.startswith("."):
        continue
    stem = path.stem.lower()
    masks.add(stem[: -len("_pixels0")] if stem.endswith("_pixels0") else stem)
names = []
for path in sorted(ms.IMAGE_DIR.iterdir()):
    if not path.is_file() or path.suffix.lower() not in ms.EXTENSIONS or path.name.startswith("."):
        continue
    if path.name.lower() in ms.EXCLUDED_IMAGES:
        continue
    if path.stem.lower() in masks:
        names.append(path.name)
print("names entering the shuffle:", len(names))
random.Random(ms.SEED).shuffle(names)
n_train, n_val = int(len(names) * ms.TRAIN_FRACTION), int(len(names) * ms.VAL_FRACTION)
new = {"train": names[:n_train], "val": names[n_train:n_train + n_val], "test": names[n_train + n_val:]}

moved = False
for split, members in new.items():
    (OUT / f"{split}.txt").write_text("\n".join(sorted(members)) + "\n", encoding="utf-8")
    old = set(Path(f"outputs/splits/{split}.txt").read_text(encoding="utf-8").split())
    added, removed = sorted(set(members) - old), sorted(old - set(members))
    moved |= bool(added or removed)
    targets = 0
    if split != "train":
        for n in members:
            stem = Path(n).stem
            mask = cv2.imread(str(ms.MASK_DIR / f"{stem}_pixels0.png"), cv2.IMREAD_GRAYSCALE)
            targets += cv2.connectedComponents((mask > 0).astype("uint8"), connectivity=8)[0] - 1
    print(f"{split:5s}: {len(members)} images (stored: {len(old)})"
          + (f", {targets} targets" if split != "train" else "")
          + f"; added vs stored: {added or 'none'}; removed vs stored: {removed or 'none'}")
print("split identical to stored outputs/splits:", not moved)
