# file: scripts/download_pangaea.py
"""
Download the PANGAEA DARTIS-2019 Oil Spill SAR Dataset.

Dataset: Yang & Singha (2025) - Oil slicks, look-alikes and remarkable SAR
         signatures in Sentinel-1 imagery in the Eastern Mediterranean Sea.
DOI:     https://doi.org/10.1594/PANGAEA.980773

This script downloads the metadata table and provides instructions for
downloading the full image patches from the PANGAEA repository.
"""

import os
import sys
import csv
import json
import logging
import argparse
import urllib.request
import urllib.error
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# PANGAEA dataset metadata URL (tab-delimited text)
PANGAEA_TAB_URL = "https://doi.org/10.1594/PANGAEA.980773?format=textfile"
PANGAEA_DOI = "10.1594/PANGAEA.980773"


def download_metadata(output_dir: Path):
    """Download the PANGAEA metadata table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "DARTIS_2019.tab"

    if metadata_path.exists():
        logging.info(f"Metadata already exists at {metadata_path}")
        return metadata_path

    logging.info(f"Downloading metadata from PANGAEA...")
    try:
        urllib.request.urlretrieve(PANGAEA_TAB_URL, str(metadata_path))
        logging.info(f"Metadata saved to {metadata_path}")
    except urllib.error.URLError as e:
        logging.error(f"Failed to download metadata: {e}")
        logging.info("Please download manually from:")
        logging.info(f"  https://doi.org/10.1594/PANGAEA.980773?format=textfile")
        return None

    return metadata_path


def parse_metadata(metadata_path: Path):
    """Parse the PANGAEA tab-delimited metadata to extract patch info."""
    patches = []

    with open(metadata_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Skip header comment lines (start with /*)
    data_start = 0
    for i, line in enumerate(lines):
        if not line.startswith('/*') and not line.startswith('*/') and line.strip():
            data_start = i
            break

    # Parse tab-delimited data
    header = None
    for line in lines[data_start:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split('\t')
        if header is None:
            header = parts
            continue
        if len(parts) >= len(header):
            row = dict(zip(header, parts))
            patches.append(row)

    logging.info(f"Parsed {len(patches)} patch records from metadata")
    return patches


def create_sample_dataset(output_dir: Path, num_oil: int = 50, num_nooil: int = 50):
    """
    Create a synthetic sample dataset for development/testing when the full
    PANGAEA download is not available.

    Generates realistic-looking SAR image patches with synthetic oil spills
    using noise patterns and dark-spot simulation.
    """
    import numpy as np
    from PIL import Image

    train_img_dir = output_dir / "train_images"
    train_mask_dir = output_dir / "train_masks"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_mask_dir.mkdir(parents=True, exist_ok=True)

    size = 256
    total = num_oil + num_nooil

    logging.info(f"Generating {total} synthetic SAR training samples...")

    for i in range(total):
        # Create realistic SAR-like background with speckle noise
        # SAR images have multiplicative speckle noise (Rayleigh distributed)
        base_intensity = np.random.uniform(100, 200)
        img = np.random.rayleigh(scale=base_intensity / 1.5, size=(size, size))
        img = np.clip(img, 0, 255).astype(np.uint8)

        mask = np.zeros((size, size), dtype=np.uint8)

        if i < num_oil:
            # OIL SPILL PATCH: add dark regions simulating oil
            num_spills = np.random.randint(1, 4)
            for _ in range(num_spills):
                # Random elliptical dark region
                cx = np.random.randint(40, size - 40)
                cy = np.random.randint(40, size - 40)
                rx = np.random.randint(15, 60)
                ry = np.random.randint(10, 40)
                angle = np.random.uniform(0, 360)

                # Create elliptical mask
                Y, X = np.ogrid[:size, :size]
                cos_a = np.cos(np.radians(angle))
                sin_a = np.sin(np.radians(angle))
                X_rot = (X - cx) * cos_a + (Y - cy) * sin_a
                Y_rot = -(X - cx) * sin_a + (Y - cy) * cos_a
                ellipse = (X_rot / rx) ** 2 + (Y_rot / ry) ** 2 <= 1.0

                # Oil appears dark in SAR VV
                dark_value = np.random.randint(5, 40)
                img[ellipse] = dark_value + np.random.randint(-5, 5, size=img[ellipse].shape).clip(0, 50)

                # Mark mask
                mask[ellipse] = 255

            tag = f"oil_{i:04d}"
        else:
            # NO-OIL PATCH: just ocean with speckle, no modifications
            tag = f"nooil_{i:04d}"

        # Save
        Image.fromarray(img).save(train_img_dir / f"{tag}.png")
        Image.fromarray(mask).save(train_mask_dir / f"{tag}.png")

    logging.info(f"Saved {num_oil} oil + {num_nooil} no-oil patches to {output_dir}")
    logging.info(f"  Images: {train_img_dir}")
    logging.info(f"  Masks:  {train_mask_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare the PANGAEA DARTIS-2019 SAR oil spill dataset"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="data",
        help="Output directory for downloaded data (default: data/)"
    )
    parser.add_argument(
        "--generate-synthetic", action="store_true",
        help="Generate synthetic SAR training data (for development without full PANGAEA download)"
    )
    parser.add_argument(
        "--num-oil", type=int, default=200,
        help="Number of synthetic oil spill patches to generate (default: 200)"
    )
    parser.add_argument(
        "--num-nooil", type=int, default=200,
        help="Number of synthetic no-oil patches to generate (default: 200)"
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.generate_synthetic:
        create_sample_dataset(output_dir, args.num_oil, args.num_nooil)
        return

    # Download metadata
    metadata_path = download_metadata(output_dir / "pangaea_raw")

    if metadata_path:
        patches = parse_metadata(metadata_path)

        # Save parsed metadata as JSON for easy programmatic access
        json_path = output_dir / "pangaea_raw" / "patches_metadata.json"
        with open(json_path, 'w') as f:
            json.dump(patches, f, indent=2)
        logging.info(f"Parsed metadata saved to {json_path}")

    print("\n" + "=" * 70)
    print("PANGAEA DATASET DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print(f"""
The full PANGAEA DARTIS-2019 dataset must be downloaded manually due to
PANGAEA's access policies.

Steps:
1. Visit: https://doi.org/10.1594/PANGAEA.980773
2. Click 'Download dataset as tab-delimited text' for metadata
3. Download individual image patches (GeoTIFF files)
4. Place oil patches in:    {output_dir / 'pangaea_raw' / 'oil'}
5. Place no-oil patches in: {output_dir / 'pangaea_raw' / 'no_oil'}

After downloading, run:
    python scripts/prepare_dataset.py --input-dir {output_dir / 'pangaea_raw'}

ALTERNATIVE (for development/testing):
    python scripts/download_pangaea.py --generate-synthetic --num-oil 200 --num-nooil 200

This will generate synthetic SAR training data that mimics the PANGAEA
dataset structure for immediate model training.
""")


if __name__ == "__main__":
    main()
