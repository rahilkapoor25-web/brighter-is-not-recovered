"""Download the LIS dataset (sRGB dark/normal images + annotations) from Hugging Face.

Usage:  python -m src.download_data --out /tmp/LIS
The RAW folders are skipped: this study uses sRGB images only.
"""
import argparse
from huggingface_hub import snapshot_download

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/LIS")
args = p.parse_args()

path = snapshot_download(
    "Linwei-Chen/LIS",
    repo_type="dataset",
    local_dir=args.out,
    allow_patterns=["RGB_Normal/*", "RGB_Dark/*", "annotations/*", "README.md"],
)
print("LIS downloaded to", path)
