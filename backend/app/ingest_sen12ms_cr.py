"""
ingest_sen12ms_cr.py
--------------------
Convert SEN12MS-CR optical Sentinel-2 patches into the backend's existing
LISS-style clean-patch training format.

The current U-Net expects 3 optical channels plus one mask channel. SEN12MS-CR
Sentinel-2 optical files usually contain 13 bands, so this script extracts:
    B3  -> Green
    B4  -> Red
    B8  -> NIR
and saves normalized (H, W, 3) float32 .npy patches under data/patches.

Usage examples:
    python -m app.ingest_sen12ms_cr --root data/downloaded/sen12ms-cr --max_patches 2000
    python -m app.ingest_sen12ms_cr --root D:/datasets/SEN12MS-CR --out_dir data/patches_sen12mscr
"""

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import rasterio

from app.config import DOWNLOADED_DIR, PATCH_DIR, PATCH_SIZE
from app.core.geo_utils import normalize_bands

S2_GREEN_RED_NIR_INDICES = (2, 3, 7)  # Sentinel-2 B3, B4, B8 in common 13-band order.


def is_clear_s2_file(path: Path) -> bool:
    """Prefer cloud-free S2 optical files; skip SAR, masks, cloudy optical, previews, and labels."""
    lowered = "/".join(part.lower() for part in path.parts)
    name = path.name.lower()

    if path.suffix.lower() not in {".tif", ".tiff"}:
        return False
    if any(token in lowered for token in ["s1", "sar", "mask", "label", "cloudy"]):
        return False
    return "s2" in lowered or "sentinel-2" in lowered or name.endswith(".tif")


def iter_candidate_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*.tif")) + sorted(root.rglob("*.tiff")):
        if is_clear_s2_file(path):
            yield path


def read_liss_style_patch(path: Path) -> np.ndarray | None:
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)  # (C, H, W)

    if arr.ndim != 3 or arr.shape[1] < 8 or arr.shape[2] < 8:
        return None

    if arr.shape[0] >= 8:
        arr = arr[list(S2_GREEN_RED_NIR_INDICES)]
    elif arr.shape[0] >= 3:
        arr = arr[:3]
    else:
        return None

    image = np.transpose(arr, (1, 2, 0))  # (H, W, C)
    image, _ = normalize_bands(image, per_band=True)

    if image.shape[0] != PATCH_SIZE or image.shape[1] != PATCH_SIZE:
        image = cv2.resize(image, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA)

    if not np.isfinite(image).all():
        return None
    if np.count_nonzero(image) / image.size < 0.05:
        return None

    return np.clip(image, 0, 1).astype(np.float32)


def save_patch(image: np.ndarray, source_path: Path, index: int, out_dir: Path, previews: bool) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = source_path.stem.replace(" ", "_").replace(".", "_")
    npy_path = out_dir / f"sen12mscr_{index:06d}_{safe_stem}.npy"
    np.save(npy_path, image)

    if previews and index % 100 == 0:
        preview = (np.clip(image, 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"sen12mscr_{index:06d}_{safe_stem}_preview.png"), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))

    return npy_path


def ingest(root: Path, out_dir: Path, max_patches: int | None, previews: bool) -> int:
    if not root.exists():
        raise FileNotFoundError(f"SEN12MS-CR root folder does not exist: {root}")

    saved = 0
    scanned = 0
    for path in iter_candidate_files(root):
        scanned += 1
        patch = read_liss_style_patch(path)
        if patch is None:
            continue
        save_patch(patch, path, saved, out_dir, previews)
        saved += 1
        if saved % 250 == 0:
            print(f"[ingest_sen12ms_cr] saved {saved} patches after scanning {scanned} files...")
        if max_patches is not None and saved >= max_patches:
            break

    print(f"[ingest_sen12ms_cr] Complete. Scanned {scanned} files, saved {saved} patches to {out_dir}")
    return saved


def main() -> None:
    default_root = DOWNLOADED_DIR / "sen12ms-cr"
    parser = argparse.ArgumentParser(description="Ingest SEN12MS-CR optical S2 data into LISS-style training patches.")
    parser.add_argument("--root", default=str(default_root), help="Extracted SEN12MS-CR dataset root folder.")
    parser.add_argument("--out_dir", default=str(PATCH_DIR), help="Output folder for .npy training patches.")
    parser.add_argument("--max_patches", type=int, default=2000, help="Limit patches for hackathon-friendly training. Use 0 for no limit.")
    parser.add_argument("--no_previews", action="store_true", help="Skip occasional PNG previews.")
    args = parser.parse_args()

    max_patches = None if args.max_patches == 0 else args.max_patches
    ingest(Path(args.root), Path(args.out_dir), max_patches=max_patches, previews=not args.no_previews)


if __name__ == "__main__":
    main()
