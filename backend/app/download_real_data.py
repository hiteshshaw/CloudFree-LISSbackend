"""
download_real_data.py
---------------------
Helper script to download a public satellite imagery dataset (EuroSAT RGB)
to provide realistic land cover textures for training.

Downloads EuroSAT (27,000 images, 64x64, Sentinel-2 RGB) and extracts it
to `data/downloaded/eurosat`. During data preprocessing, we will load these,
resize or tile them to 256x256, and save them as training patches.
"""

import os
import zipfile
import urllib.request
import ssl
import shutil
from pathlib import Path
from app.config import DOWNLOADED_DIR

EUROSAT_URL = "https://madm.dfki.de/files/sentinel/EuroSAT.zip"

def download_eurosat(dest_dir: Path = DOWNLOADED_DIR) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "EuroSAT.zip"
    extract_path = dest_dir / "eurosat"

    if extract_path.exists() and any(extract_path.iterdir()):
        print(f"[download_real_data] EuroSAT already downloaded and extracted at {extract_path}")
        return extract_path

    print(f"[download_real_data] Downloading EuroSAT dataset (~90MB) from {EUROSAT_URL}...")
    try:
        # Bypass SSL verification to avoid CERTIFICATE_VERIFY_FAILED error on Windows
        ssl_context = ssl._create_unverified_context()
        
        # We need to manually write the chunk downloader since urllib.request.urlretrieve
        # doesn't take an ssl context parameter in older python versions.
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl_context))
        urllib.request.install_opener(opener)

        def progress_hook(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, int(downloaded * 100 / total_size)) if total_size > 0 else 0
            if block_num % 1000 == 0:
                print(f"Downloaded {downloaded // (1024*1024)}MB / {total_size // (1024*1024)}MB ({percent}%)")

        urllib.request.urlretrieve(EUROSAT_URL, str(zip_path), progress_hook)
        print("[download_real_data] Download completed. Extracting...")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(str(dest_dir))
        
        # Clean up zip
        zip_path.unlink()

        # EuroSAT usually extracts to a folder named "2750sms" or "EuroSAT"
        # Let's locate it and rename to "eurosat"
        extracted_dirs = [d for d in dest_dir.iterdir() if d.is_dir() and d.name != "eurosat"]
        if extracted_dirs:
            shutil.move(str(extracted_dirs[0]), str(extract_path))

        print(f"[download_real_data] EuroSAT dataset extracted successfully to {extract_path}")
        return extract_path
    except Exception as e:
        print(f"[download_real_data] Error downloading EuroSAT: {e}")
        print("[download_real_data] Proceeding with diverse synthetic generator fallback instead.")
        return None

if __name__ == "__main__":
    download_eurosat()
