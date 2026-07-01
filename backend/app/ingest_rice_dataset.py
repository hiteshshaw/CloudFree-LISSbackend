"""
ingest_rice_dataset.py
----------------------
Convert RICE cloud-removal labels into the backend patch format.

RICE folders:
  RICE1/cloud, RICE1/label
  RICE2/cloud, RICE2/label, RICE2/mask

The current training loop learns from clean target patches and synthesizes clouds
on the fly, so we import the clear `label` images as normalized RGB .npy patches.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from app.config import DOWNLOADED_DIR, PATCH_DIR, PATCH_SIZE


def load_rgb(path: Path, patch_size: int) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    if image.size != (patch_size, patch_size):
        image = image.resize((patch_size, patch_size), Image.Resampling.BICUBIC)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return arr


def iter_label_files(root: Path, subset: str):
    subsets = [subset] if subset.lower() != "all" else ["RICE1", "RICE2"]
    for name in subsets:
        label_dir = root / name / "label"
        if not label_dir.exists():
            print(f"[rice] Missing label folder: {label_dir}")
            continue
        for path in sorted(label_dir.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem):
            yield name, path


def import_rice(root: Path, subset: str = "RICE2", max_patches: int | None = None, prefix: str = "rice") -> int:
    PATCH_DIR.mkdir(parents=True, exist_ok=True)
    count = 0

    for dataset_name, label_path in iter_label_files(root, subset):
        if max_patches is not None and count >= max_patches:
            break

        arr = load_rgb(label_path, PATCH_SIZE)
        out_path = PATCH_DIR / f"{prefix}_{dataset_name.lower()}_{label_path.stem}.npy"
        np.save(out_path, arr.astype(np.float32))
        count += 1

        if count % 100 == 0:
            print(f"[rice] Imported {count} clear patches...")

    print(f"[rice] Done. Imported {count} clear patches into {PATCH_DIR}")
    return count


def main():
    parser = argparse.ArgumentParser(description="Import RICE clear labels as training patches.")
    parser.add_argument("--root", type=Path, default=DOWNLOADED_DIR / "rice")
    parser.add_argument("--subset", choices=["RICE1", "RICE2", "all"], default="RICE2")
    parser.add_argument("--max_patches", type=int, default=None)
    parser.add_argument("--prefix", type=str, default="rice")
    args = parser.parse_args()

    import_rice(args.root, subset=args.subset, max_patches=args.max_patches, prefix=args.prefix)


if __name__ == "__main__":
    main()
