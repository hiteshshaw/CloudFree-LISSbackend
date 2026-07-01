"""
data_preprocessing.py
----------------------
Stage 1 of the pipeline: turn raw LISS-IV GeoTIFF scenes, downloaded real
datasets, or generated diverse synthetic scenes into normalized 256x256 patches.

Responsibilities:
    1. Read GeoTIFF satellite images with Rasterio.
    2. Normalize image bands to [0, 1].
    3. Ingest real datasets (EuroSAT) from downloaded folder and resize to 256x256.
    4. Generate diverse synthetic terrain scenes (urban, agriculture, forest, water, desert)
       if no real data is found, creating a much larger and more realistic fallback dataset.
    5. Split large images into 256x256 patches.
    6. Save patches to disk as .npy.
"""

import argparse
from pathlib import Path
from typing import List, Tuple
import os

import cv2
import numpy as np
import rasterio

from app.config import RAW_DIR, PATCH_DIR, DOWNLOADED_DIR, PATCH_SIZE, PATCH_STRIDE
from app.core.geo_utils import read_geotiff, normalize_bands, pad_to_multiple


def load_and_normalize(filepath: str) -> Tuple[np.ndarray, dict, dict]:
    """Read a GeoTIFF and normalize its bands to [0, 1]."""
    image, profile = read_geotiff(filepath)
    normalized, stats = normalize_bands(image, per_band=True)
    return normalized, profile, stats


def extract_patches(
    image: np.ndarray,
    patch_size: int = PATCH_SIZE,
    stride: int = PATCH_STRIDE,
    min_valid_fraction: float = 0.05,
) -> List[Tuple[np.ndarray, Tuple[int, int]]]:
    """Slide a (patch_size x patch_size) window over a (H, W, C) image."""
    padded, _ = pad_to_multiple(image, patch_size) if stride == patch_size else (image, (0, 0))
    h, w = padded.shape[:2]

    patches = []
    for top in range(0, h - patch_size + 1, stride):
        for left in range(0, w - patch_size + 1, stride):
            patch = padded[top:top + patch_size, left:left + patch_size]
            if np.count_nonzero(patch) / patch.size < min_valid_fraction:
                continue
            patches.append((patch, (top, left)))
    return patches


def save_patches(
    patches: List[Tuple[np.ndarray, Tuple[int, int]]],
    scene_name: str,
    out_dir: str = PATCH_DIR,
    save_preview: bool = True,
) -> List[str]:
    """Save each patch as a .npy file and optionally an 8-bit PNG preview."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    for patch, (top, left) in patches:
        stem = f"{scene_name}_r{top}_c{left}"
        npy_path = out_dir / f"{stem}.npy"
        np.save(npy_path, patch.astype(np.float32))
        saved_paths.append(str(npy_path))

        if save_preview:
            preview = (np.clip(patch, 0, 1) * 255).astype(np.uint8)
            if preview.shape[-1] >= 3:
                preview_rgb = preview[..., :3]
            else:
                preview_rgb = cv2.cvtColor(preview[..., 0], cv2.COLOR_GRAY2BGR)
            cv2.imwrite(str(out_dir / f"{stem}_preview.png"), cv2.cvtColor(preview_rgb, cv2.COLOR_RGB2BGR))

    return saved_paths


def process_scene(filepath: str, out_dir: str = PATCH_DIR) -> List[str]:
    """End-to-end: read -> normalize -> patch -> save, for one raster file."""
    scene_name = Path(filepath).stem
    normalized, profile, stats = load_and_normalize(filepath)
    patches = extract_patches(normalized)
    saved = save_patches(patches, scene_name, out_dir)
    print(f"[data_preprocessing] {scene_name}: {len(saved)} patches saved "
          f"from a {normalized.shape[0]}x{normalized.shape[1]} scene.")
    return saved


def process_liss4_directory(dir_path: str, out_dir: str = PATCH_DIR) -> List[str]:
    """
    End-to-end: reads a standard LISS-IV folder containing BAND2.tif, BAND3.tif, BAND4.tif,
    stacks them into (Green, Red, NIR), normalizes, extracts patches, and saves them.
    """
    dir_path = Path(dir_path)
    scene_name = dir_path.name
    
    b2_path = dir_path / "BAND2.tif"
    b3_path = dir_path / "BAND3.tif"
    b4_path = dir_path / "BAND4.tif"
    
    if not (b2_path.exists() and b3_path.exists() and b4_path.exists()):
        print(f"[data_preprocessing] Error: Missing LISS-IV bands in {dir_path}")
        return []
        
    print(f"[data_preprocessing] Reading LISS-IV bands for {scene_name}...")
    b2_img, profile = read_geotiff(str(b2_path))
    b3_img, _ = read_geotiff(str(b3_path))
    b4_img, _ = read_geotiff(str(b4_path))
    
    # Stack bands to form a 3-channel image: (H, W, 3) representing (Green, Red, NIR)
    stacked_image = np.concatenate([b2_img, b3_img, b4_img], axis=-1)
    
    print(f"[data_preprocessing] Normalizing and patching {scene_name} (shape {stacked_image.shape})...")
    normalized, stats = normalize_bands(stacked_image, per_band=True)
    patches = extract_patches(normalized)
    saved = save_patches(patches, scene_name, out_dir)
    
    print(f"[data_preprocessing] {scene_name}: {len(saved)} patches saved from LISS-IV scene.")
    return saved


# ── Diverse Terrain Generator (Fallback / Data Augment) ─────────────────────

def generate_complex_synthetic_scene(scene_type: str, seed: int, size: int = 1024) -> np.ndarray:
    """
    Generate highly structured synthetic terrains (urban, agric, forest, water, desert)
    to provide the model with a diverse training ground representation.
    """
    rng = np.random.default_rng(seed)
    # 3 bands: Green, Red, NIR
    scene = np.zeros((3, size, size), dtype=np.float32)
    y, x = np.mgrid[0:size, 0:size]

    if scene_type == "urban":
        # Grid layout with roads and building blocks
        roads_x = (x % 128 < 16) | (x % 256 < 20)
        roads_y = (y % 128 < 16) | (y % 256 < 20)
        roads = roads_x | roads_y
        
        # Buildings/blocks have varied roofs (red/gray) and concrete (green/red neutral, low NIR)
        concrete_r = rng.uniform(0.3, 0.5, (size, size))
        concrete_g = concrete_r * 0.95
        concrete_n = concrete_r * 0.9

        # Add red roofs
        roofs = (x % 32 > 8) & (y % 32 > 8) & (~roads)
        concrete_r[roofs] = rng.uniform(0.6, 0.8)
        concrete_g[roofs] = rng.uniform(0.2, 0.3)
        concrete_n[roofs] = rng.uniform(0.25, 0.35)

        # Roads are dark gray
        concrete_r[roads] = 0.15
        concrete_g[roads] = 0.15
        concrete_n[roads] = 0.12

        scene[0] = concrete_g
        scene[1] = concrete_r
        scene[2] = concrete_n

    elif scene_type == "agriculture":
        # Checkerboard fields of different crops
        field_grid = (x // 128) + (y // 128) * 8
        crop_type = (field_grid % 5).astype(np.int32)
        
        # Set colors per crop type
        # Crops: 0 = fallow (brown), 1 = dense crop (high NIR), 2 = moderate crop, 3 = dry crop, 4 = bare soil
        r_vals = [0.4, 0.15, 0.25, 0.35, 0.45]
        g_vals = [0.35, 0.3, 0.35, 0.38, 0.40]
        n_vals = [0.38, 0.85, 0.65, 0.50, 0.42]

        for i in range(5):
            mask = crop_type == i
            scene[0][mask] = g_vals[i] + rng.normal(0, 0.02, size=np.sum(mask))
            scene[1][mask] = r_vals[i] + rng.normal(0, 0.02, size=np.sum(mask))
            scene[2][mask] = n_vals[i] + rng.normal(0, 0.02, size=np.sum(mask))

    elif scene_type == "water":
        # Coastline / River / Ocean
        river_center = size * 0.5 + 150 * np.sin(x / 200.0)
        river_mask = np.abs(y - river_center) < 80
        ocean_mask = x > size * 0.75

        # Land background is mostly vegetation/soil
        scene[0] = 0.4  # Green
        scene[1] = 0.3  # Red
        scene[2] = 0.6  # NIR

        # Water: low reflectance across all, especially NIR
        water_mask = river_mask | ocean_mask
        scene[0][water_mask] = 0.12
        scene[1][water_mask] = 0.08
        scene[2][water_mask] = 0.02

    elif scene_type == "desert":
        # Sandy dunes (high red/green, low/mid NIR, wavy noise pattern)
        dunes = np.sin(x / 40.0 + np.sin(y / 80.0) * 2.0)
        scene[0] = 0.5 + dunes * 0.08  # Green
        scene[1] = 0.6 + dunes * 0.10  # Red
        scene[2] = 0.55 + dunes * 0.05  # NIR

    else:  # forest
        # Mostly dense forest (high NIR, moderate green, low red)
        forest_density = np.sin(x / 80.0) * np.cos(y / 80.0) * 0.3 + 0.7
        scene[0] = 0.3 * forest_density
        scene[1] = 0.15 * forest_density
        scene[2] = 0.85 * forest_density

    # Add high-frequency noise/texture (roughness)
    noise = rng.normal(0, 0.02, (3, size, size))
    scene = np.clip(scene + noise, 0, 1)
    return scene * 10000.0


def process_downloaded_eurosat(out_dir: str = PATCH_DIR) -> int:
    """
    Ingests downloaded EuroSAT RGB images, resizes them to 256x256,
    and saves them as training patches.
    """
    eurosat_dir = DOWNLOADED_DIR / "eurosat"
    if not eurosat_dir.exists():
        return 0

    image_paths = list(eurosat_dir.glob("**/*.jpg")) + list(eurosat_dir.glob("**/*.png"))
    if not image_paths:
        return 0

    print(f"[data_preprocessing] Found {len(image_paths)} EuroSAT images. Ingesting first 800...")
    count = 0
    # Keep it diverse, skip to get a good mix
    for filepath in image_paths[:800]:
        img = cv2.imread(str(filepath))
        if img is None:
            continue
        # EuroSAT is BGR, let's map it to float32 [0,1] RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # Resize from 64x64 to 256x256 using bilinear interpolation
        img_resized = cv2.resize(img, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_LINEAR)
        
        # Save as training patch
        stem = f"eurosat_{count:04d}"
        npy_path = Path(out_dir) / f"{stem}.npy"
        np.save(npy_path, img_resized)

        # Occasional previews
        if count % 50 == 0:
            preview_bgr = cv2.cvtColor((img_resized * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(Path(out_dir) / f"{stem}_preview.png"), preview_bgr)
        
        count += 1

    print(f"[data_preprocessing] Ingested {count} EuroSAT patches successfully.")
    return count


def process_all_raw_scenes(raw_dir: str = RAW_DIR, out_dir: str = PATCH_DIR) -> None:
    """Batch-process every raw GeoTIFF + check EuroSAT + generate fallbacks."""
    raw_dir = Path(raw_dir)
    rasters = sorted(list(raw_dir.glob("*.tif")) + list(raw_dir.glob("*.tiff")))

    # Step 1: Process real GeoTIFF scenes in raw/
    real_scene_patches = 0
    for raster_path in rasters:
        if raster_path.name != "placeholder_scene.tif":
            process_scene(str(raster_path), out_dir)
            real_scene_patches += 1

    # Step 2: Try to process downloaded real datasets
    eurosat_patches = process_downloaded_eurosat(out_dir)

    # Step 3: If no real data patches exist, or we want a robust fallback dataset,
    # generate a highly diverse set of synthetic scenes
    if real_scene_patches == 0 and eurosat_patches == 0:
        print("[data_preprocessing] No real raw GeoTIFFs or EuroSAT dataset found.")
        print("[data_preprocessing] Generating a set of 25 diverse synthetic terrain scenes...")
        
        # Let's generate multiple scenes of each type
        terrain_types = ["urban", "agriculture", "water", "desert", "forest"]
        generated_count = 0
        for i, t_type in enumerate(terrain_types * 5):  # 25 total scenes
            scene_data = generate_complex_synthetic_scene(t_type, seed=i*13 + 42)
            
            # Save the scene as a TIFF first
            scene_path = raw_dir / f"synth_{t_type}_{i}.tif"
            
            transform = rasterio.transform.from_origin(78.0, 25.0, 0.0000522, 0.0000522)
            profile = {
                "driver": "GTiff",
                "height": 1024,
                "width": 1024,
                "count": 3,
                "dtype": "float32",
                "crs": "EPSG:4326",
                "transform": transform,
                "nodata": 0,
            }
            with rasterio.open(scene_path, "w", **profile) as dst:
                dst.write(scene_data)
                
            # Process it to extract patches
            process_scene(str(scene_path), out_dir)
            generated_count += 1

        print(f"[data_preprocessing] Generated {generated_count} diverse synthetic scenes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess GeoTIFFs, EuroSAT or generate synthetic terrain patches.")
    parser.add_argument("--raw_dir", default=str(RAW_DIR), help="Folder containing raw GeoTIFF scenes.")
    parser.add_argument("--out_dir", default=str(PATCH_DIR), help="Folder to save .npy patches into.")
    args = parser.parse_args()

    process_all_raw_scenes(args.raw_dir, args.out_dir)
