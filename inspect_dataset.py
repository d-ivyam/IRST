
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_valid_images(folder):
    results = []

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if "__MACOSX" in path.parts:
            continue

        if path.name.startswith(("._", ".")):
            continue

        if path.suffix.lower() in EXTENSIONS:
            results.append(path)

    return sorted(results)


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR.resolve()}")

    files = find_valid_images(DATA_DIR)

    # Classify files based on their parent folder.
    mask_keywords = ("mask", "annotation", "label", "ground_truth", "gt")

    mask_files = [
        path for path in files
        if any(
            keyword in part.lower()
            for part in path.parts[:-1]
            for keyword in mask_keywords
        )
    ]

    image_files = [path for path in files if path not in mask_files]

    print("=" * 60)
    print("IRST DATASET INSPECTION")
    print("=" * 60)
    print(f"Total valid files: {len(files)}")
    print(f"Image candidates:  {len(image_files)}")
    print(f"Mask candidates:   {len(mask_files)}")

    # Print filenames BEFORE matching, so this always runs.
    print("\nFirst 30 image filenames:")
    for path in image_files[:30]:
        print(" ", path.name)

    print("\nFirst 30 mask filenames:")
    for path in mask_files[:30]:
        print(" ", path.name)

    masks_by_stem = {}

    for mask_path in mask_files:
        mask_stem = mask_path.stem.lower()

        if mask_stem.endswith("_pixels0"):
            mask_stem = mask_stem[:-len("_pixels0")]

        masks_by_stem[mask_stem] = mask_path

    pairs = []

    for image_path in image_files:
        image_stem = image_path.stem.lower()

        if image_stem in masks_by_stem:
            pairs.append((image_path, masks_by_stem[image_stem]))

    print(f"\nMatched pairs: {len(pairs)}")

    if not pairs:
        print(
            "\nNo exact filename matches. Use the filename lists above "
            "to determine the dataset's naming convention."
        )
        return

    image_path, mask_path = pairs[0]

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise RuntimeError("Could not load the selected image or mask.")

    if image.shape != mask.shape:
        raise ValueError(
            f"Image shape {image.shape} != mask shape {mask.shape}"
        )

    binary_mask = mask > 0

    print("\nSelected sample:")
    print("Image:", image_path)
    print("Mask: ", mask_path)
    print("Image dimensions:", image.shape)
    print("Mask dimensions: ", mask.shape)
    print("Image intensity range:", int(image.min()), "to", int(image.max()))
    print("Annotated pixels:", int(binary_mask.sum()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Infrared Image")

    axes[1].imshow(binary_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground-Truth Mask")

    axes[2].imshow(image, cmap="gray")
    axes[2].imshow(binary_mask, cmap="autumn", alpha=0.8)
    axes[2].set_title("Target Overlay")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / "dataset_inspection.png"
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"\nSaved visualization to: {output_path.resolve()}")

    plt.show()


if __name__ == "__main__":
    main()
