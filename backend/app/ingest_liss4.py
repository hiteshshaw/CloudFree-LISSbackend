import argparse
from pathlib import Path
from app.data_preprocessing import process_liss4_directory

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a LISS-IV dataset folder (with BAND2, BAND3, BAND4 TIFFs) into training patches.")
    parser.add_argument("dir_path", type=str, help="Path to the LISS-IV directory")
    args = parser.parse_args()

    dir_path = Path(args.dir_path)
    if not dir_path.is_dir():
        print(f"Error: {dir_path} is not a directory.")
    else:
        print(f"Starting ingestion for LISS-IV directory: {dir_path}")
        process_liss4_directory(str(dir_path))
        print("Ingestion complete.")
