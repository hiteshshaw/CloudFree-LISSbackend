"""
api.py
------
Stage 7: FastAPI service that exposes the cloud-removal pipeline over HTTP,
so the MeghMukt AI frontend (or any client) can drive it.

Endpoints
---------
POST /upload            -> upload a cloudy image (GeoTIFF/PNG/JPG); returns a job_id
POST /generate-mask      -> compute (or accept) a cloud mask for a job
POST /reconstruct        -> run the U-Net and produce the cloud-free output
GET  /metrics/{job_id}   -> fetch quality metrics for a completed job
GET  /download-output/{job_id}?kind=reconstructed|mask|metrics -> download a result file
GET  /health             -> simple liveness check

A "job" is just a folder of files keyed by a UUID, kept in memory + on disk
so this stays a simple, dependency-free prototype (swap for a real DB in
production).

Run:
    uvicorn app.api:app --reload --port 8000
"""

import json
import shutil
import uuid
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import UPLOAD_DIR, RECON_DIR, MASK_DIR, METRICS_DIR, CHECKPOINT_PATH
from app.core.geo_utils import read_geotiff, normalize_bands, denormalize_bands, write_geotiff, make_fallback_profile
from app.cloud_mask import compute_brightness_mask, load_user_mask, save_mask, cloud_coverage_percent
from app.inference import load_model, run_inference
from app.metrics import evaluate_all

app = FastAPI(
    title="MeghMukt AI — Cloud Removal Backend",
    description="Generative AI cloud removal for LISS-IV satellite imagery (hackathon prototype).",
    version="0.1.0-prototype",
)

# Allow the React/Vite frontend (any origin, for demo purposes) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory job registry. Keys are job_id strings; values hold file paths
# and intermediate state. Restarting the server clears this (fine for a demo).
JOBS: dict = {}

# Load the model once at startup and reuse it across requests instead of
# re-loading from disk on every call.
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(CHECKPOINT_PATH)
    return _MODEL


GEOSPATIAL_EXTENSIONS = {".tif", ".tiff"}


def _load_any_image(path: Path):
    """
    Read either a GeoTIFF (via rasterio, preserving geo metadata) or a
    regular image (PNG/JPG via OpenCV). Always returns (H, W, C) float32
    in raw value range plus a rasterio-style profile (None for non-geo files).
    """
    if path.suffix.lower() in GEOSPATIAL_EXTENSIONS:
        image, profile = read_geotiff(str(path))
        return image, profile
    else:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail=f"Could not read image file: {path.name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        profile = make_fallback_profile(rgb.shape[0], rgb.shape[1], rgb.shape[2])
        return rgb, profile


@app.get("/health")
def health():
    """Simple liveness check."""
    return {"status": "ok", "service": "MeghMukt AI backend", "mode": "prototype"}


@app.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    """
    Upload a cloudy satellite image (GeoTIFF, PNG, or JPG).
    Creates a new job and stores the raw file + its normalized array.

    Returns: job_id, image shape, and basic file info to drive the next steps.
    """
    job_id = str(uuid.uuid4())
    job_dir = Path(UPLOAD_DIR) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    dest_path = job_dir / file.filename
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        image, profile = _load_any_image(dest_path)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read uploaded image: {e}")

    normalized, stats = normalize_bands(image, per_band=True)

    JOBS[job_id] = {
        "raw_path": str(dest_path),
        "profile": profile,
        "norm_stats": stats,
        "shape": normalized.shape,
        "normalized_path": str(job_dir / "normalized.npy"),
    }
    np.save(JOBS[job_id]["normalized_path"], normalized)

    return {
        "job_id": job_id,
        "filename": file.filename,
        "shape": {"height": normalized.shape[0], "width": normalized.shape[1], "bands": normalized.shape[2]},
        "is_geospatial": profile.get("crs") is not None,
        "message": "Upload successful. Call /generate-mask next.",
    }


@app.post("/generate-mask")
async def generate_mask(
    job_id: str = Form(...),
    threshold: float = Form(0.65),
    mask_file: Optional[UploadFile] = File(None),
):
    """
    Generate a cloud mask for a previously uploaded job.

    - If `mask_file` is provided, it's used as a user-supplied mask (resized
      & binarized to match the image).
    - Otherwise, a demo brightness-threshold mask is computed automatically.

    Returns: cloud coverage % and paths to the saved PNG/GeoTIFF mask.
    """
    job = _get_job_or_404(job_id)
    normalized = np.load(job["normalized_path"])

    if mask_file is not None:
        job_dir = Path(UPLOAD_DIR) / job_id
        mask_upload_path = job_dir / f"user_mask_{mask_file.filename}"
        with open(mask_upload_path, "wb") as f:
            shutil.copyfileobj(mask_file.file, f)
        mask = load_user_mask(str(mask_upload_path), normalized.shape[:2])
        source = "user_uploaded"
    else:
        mask = compute_brightness_mask(normalized, threshold=threshold)
        source = "auto_brightness_threshold"

    png_path, tif_path = save_mask(mask, name=job_id, profile=job["profile"], out_dir=MASK_DIR)

    job["mask_path"] = str(Path(MASK_DIR) / f"{job_id}_mask.npy")
    np.save(job["mask_path"], mask)
    job["mask_png"] = png_path
    job["mask_tif"] = tif_path
    job["mask_source"] = source

    return {
        "job_id": job_id,
        "mask_source": source,
        "cloud_coverage_percent": round(cloud_coverage_percent(mask), 2),
        "mask_png": png_path,
        "mask_tif": tif_path,
        "message": "Mask ready. Call /reconstruct next.",
    }


@app.post("/reconstruct")
async def reconstruct(job_id: str = Form(...)):
    """
    Run the trained U-Net to reconstruct a cloud-free version of the
    uploaded image, using the mask generated/uploaded in /generate-mask.

    Returns: paths to the reconstructed GeoTIFF/PNG and metrics computed
    as a self-consistency check (see metrics_note in the response).
    """
    job = _get_job_or_404(job_id)
    if "mask_path" not in job:
        raise HTTPException(status_code=400, detail="No mask found for this job. Call /generate-mask first.")

    normalized = np.load(job["normalized_path"])
    mask = np.load(job["mask_path"])

    model = get_model()
    reconstructed = run_inference(normalized, mask, model=model)

    # Save outputs, preserving geospatial metadata if the source had any.
    recon_tif = Path(RECON_DIR) / f"{job_id}_reconstructed.tif"
    write_geotiff(str(recon_tif), reconstructed, job["profile"])

    recon_png = Path(RECON_DIR) / f"{job_id}_reconstructed.png"
    preview = (np.clip(reconstructed[..., :3], 0, 1) * 255).astype(np.uint8)
    cv2.imwrite(str(recon_png), cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))

    job["reconstructed_path"] = str(Path(RECON_DIR) / f"{job_id}_reconstructed.npy")
    np.save(job["reconstructed_path"], reconstructed)
    job["reconstructed_tif"] = str(recon_tif)
    job["reconstructed_png"] = str(recon_png)

    # Compute metrics against the *original* (pre-cloud) pixels outside the
    # mask as a rough self-consistency check, since we don't have ground
    # truth under real clouds. This is clearly labeled as such in the response.
    metrics = evaluate_all(reconstructed, normalized, cloud_mask=mask)
    metrics_path = Path(METRICS_DIR) / f"{job_id}_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    job["metrics_path"] = str(metrics_path)
    job["metrics"] = metrics

    return {
        "job_id": job_id,
        "reconstructed_tif": str(recon_tif),
        "reconstructed_png": str(recon_png),
        "metrics": metrics,
        "metrics_note": (
            "Computed against the uploaded image's own non-cloud pixels as a "
            "self-consistency check (no independent cloud-free ground truth was "
            "provided). For rigorous evaluation, supply a true cloud-free reference."
        ),
        "message": "Reconstruction complete. Use /download-output to retrieve files.",
    }


@app.get("/metrics/{job_id}")
def get_metrics(job_id: str):
    """Fetch previously computed metrics for a job."""
    job = _get_job_or_404(job_id)
    if "metrics" not in job:
        raise HTTPException(status_code=404, detail="No metrics yet — call /reconstruct first.")
    return {"job_id": job_id, "metrics": job["metrics"]}


@app.get("/download-output/{job_id}")
def download_output(job_id: str, kind: str = "reconstructed_tif"):
    """
    Download a result file for a job.

    `kind` options: reconstructed_tif, reconstructed_png, mask_png, mask_tif, metrics_json
    """
    job = _get_job_or_404(job_id)

    kind_map = {
        "reconstructed_tif": job.get("reconstructed_tif"),
        "reconstructed_png": job.get("reconstructed_png"),
        "mask_png": job.get("mask_png"),
        "mask_tif": job.get("mask_tif"),
        "metrics_json": job.get("metrics_path"),
    }

    path = kind_map.get(kind)
    if path is None or not Path(path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"No file of kind '{kind}' available for job {job_id}. "
                    f"Valid kinds: {list(kind_map.keys())}",
        )

    return FileResponse(path, filename=Path(path).name)


@app.get("/detect-cloud")
def detect_cloud_alias():
    """
    Friendly hint: the frontend mockup refers to this endpoint as
    '/detect-cloud', but it's implemented as POST /generate-mask
    (which can also detect automatically OR accept a user mask).
    """
    return JSONResponse(
        status_code=200,
        content={"message": "Use POST /generate-mask (job_id, optional mask_file) for cloud detection/masking."},
    )


def _get_job_or_404(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id '{job_id}'. Did you call /upload first?")
    return job


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)
