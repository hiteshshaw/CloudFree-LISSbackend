"""
config.py
---------
Central configuration for the MeghMukt AI cloud-removal pipeline.
All paths and hyperparameters used by the other modules live here so that
data_preprocessing.py, train.py, inference.py, and api.py all agree on
where things are stored.
"""

import os
from pathlib import Path

# â”€â”€ Project root & folders â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BASE_DIR = Path(__file__).resolve().parent.parent  # meghmukt-backend/

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"            # original GeoTIFFs go here
PATCH_DIR = DATA_DIR / "patches"      # 256x256 training patches
SYNTHETIC_DIR = DATA_DIR / "synthetic"  # synthetic cloudy/clean pairs
DOWNLOADED_DIR = DATA_DIR / "downloaded"  # downloaded real satellite datasets

UPLOAD_DIR = BASE_DIR / "uploads"     # files uploaded via the API

OUTPUT_DIR = BASE_DIR / "outputs"
RECON_DIR = OUTPUT_DIR / "reconstructed"
MASK_DIR = OUTPUT_DIR / "masks"
METRICS_DIR = OUTPUT_DIR / "metrics"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_PATH = CHECKPOINT_DIR / "unet_cloud_removal.pth"

# Make sure every folder exists at import time (cheap & idempotent).
for d in [
    RAW_DIR, PATCH_DIR, SYNTHETIC_DIR, DOWNLOADED_DIR, UPLOAD_DIR,
    RECON_DIR, MASK_DIR, METRICS_DIR, CHECKPOINT_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

# â”€â”€ Imagery settings â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# LISS-IV (Resourcesat-2) delivers 3 bands: Green, Red, NIR (FCC product).
# We model that here but the code degrades gracefully to any band count
# found in the actual file, so placeholder/sample RGB-ish data also works.
NUM_BANDS = 3
PATCH_SIZE = 256
PATCH_STRIDE = 256          # non-overlapping by default; set < PATCH_SIZE to overlap
NODATA_VALUE = 0

# â”€â”€ Model / training hyperparameters â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DEVICE = "cuda" if os.environ.get("FORCE_CPU", "0") != "1" else "cpu"
UNET_BASE_CHANNELS = 32      # increased from 32 for more model capacity
LEARNING_RATE = 3e-4          # slightly higher for faster convergence with warmup
BATCH_SIZE = 8
NUM_EPOCHS = 100              # increased from 30 for better convergence
WARMUP_EPOCHS = 5             # linear LR warmup before cosine decay
EARLY_STOPPING_PATIENCE = 15  # stop if no improvement for this many epochs
GRADIENT_CLIP_NORM = 1.0      # max gradient norm for clipping
L1_WEIGHT = 0.6
SSIM_WEIGHT = 0.3
EDGE_WEIGHT = 0.1             # edge-aware loss weight

# Input to the model = image bands + 1 cloud-mask channel
MODEL_IN_CHANNELS = NUM_BANDS + 1
MODEL_OUT_CHANNELS = NUM_BANDS

# â”€â”€ Cloud mask thresholding (demo heuristic) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
BRIGHTNESS_THRESHOLD = 0.65  # normalized [0,1] brightness above which = "cloud"
MASK_MORPH_KERNEL = 5        # morphological smoothing kernel size (pixels)

# â”€â”€ Misc â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
RANDOM_SEED = 42
