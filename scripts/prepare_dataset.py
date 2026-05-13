# file: scripts/prepare_dataset.py
"""
Prepare the PANGAEA DARTIS-2019 dataset for segmentation training.

Takes downloaded PANGAEA image patches (or any SAR images organized in
oil/ and no_oil/ folders) and generates:
    - Resized grayscale SAR images  → data/train_images/
    - Binary segmentation masks     → data/train_masks/

For oil patches: dark regions are segmented via adaptive thresholding
                 (oil appears dark on SAR VV polarization)
For no-oil patches: all-zero masks (pure background)
"""

import os
import argparse
import logging
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}


def generate_oil_mask(image_path: str, target_size: tuple = (256, 256)) -> tuple:
    """
    Generate a binary segmentation mask for an oil-containing SAR image.

    Uses adaptive thresholding to detect dark regions (oil spills appear
    as dark spots on SAR VV polarization imagery).

    Args:
        image_path: Path to the SAR image
        target_size: Output dimensions (H, W)

    Returns:
        (image_resized, mask) tuple of numpy arrays
    """
    # Load image as grayscale
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Try loading with rasterio for GeoTIFF
        try:
            import rasterio
            with rasterio.open(str(image_path)) as src:
                img = src.read(1)
                # Normalize to 0-255
                if img.dtype != np.uint8:
                    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        except Exception:
            logging.warning(f"Could not load image: {image_path}")
            return None, None

    # Resize
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

    # Apply Lee-like despeckling (simple box filter approximation for speed)
    denoised = cv2.GaussianBlur(img_resized, (5, 5), 0)

    # Adaptive thresholding to detect dark regions (oil)
    # Oil spills create dark patches relative to surrounding ocean
    mask = cv2.adaptiveThreshold(
        denoised, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,  # Invert: dark regions become white (oil)
        blockSize=51,           # Large block for SAR scene variation
        C=15                    # Sensitivity offset
    )

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Remove very small components (noise)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
    min_area = target_size[0] * target_size[1] * 0.005  # Min 0.5% of image area
    cleaned_mask = np.zeros_like(mask)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned_mask[labels == i] = 255

    return img_resized, cleaned_mask


def generate_nooil_mask(image_path: str, target_size: tuple = (256, 256)) -> tuple:
    """
    Generate an all-zero mask for a no-oil SAR image.

    Args:
        image_path: Path to the SAR image
        target_size: Output dimensions (H, W)

    Returns:
        (image_resized, mask) tuple of numpy arrays
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            import rasterio
            with rasterio.open(str(image_path)) as src:
                img = src.read(1)
                if img.dtype != np.uint8:
                    img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)
        except Exception:
            logging.warning(f"Could not load image: {image_path}")
            return None, None

    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    mask = np.zeros(target_size, dtype=np.uint8)

    return img_resized, mask


def collect_images(directory: Path) -> list:
    """Recursively collect all image files from a directory."""
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(directory.rglob(f"*{ext}"))
    return sorted(images)


def prepare_dataset(input_dir: Path, output_dir: Path, target_size: tuple = (256, 256),
                    val_split: float = 0.15, seed: int = 42):
    """
    Prepare the full training dataset from organized oil/no_oil folders.

    Args:
        input_dir: Directory containing oil/ and no_oil/ subdirectories
        output_dir: Root output directory (creates train_images/, train_masks/)
        target_size: Target image dimensions
        val_split: Fraction of data for validation
        seed: Random seed for reproducibility
    """
    random.seed(seed)

    oil_dir = input_dir / "oil"
    nooil_dir = input_dir / "no_oil"

    # Collect images
    oil_images = collect_images(oil_dir) if oil_dir.exists() else []
    nooil_images = collect_images(nooil_dir) if nooil_dir.exists() else []

    logging.info(f"Found {len(oil_images)} oil patches, {len(nooil_images)} no-oil patches")

    if len(oil_images) == 0 and len(nooil_images) == 0:
        logging.error("No images found! Check your input directory structure.")
        logging.info(f"Expected: {input_dir}/oil/ and {input_dir}/no_oil/")
        return

    # Create output directories
    train_img_dir = output_dir / "train_images"
    train_mask_dir = output_dir / "train_masks"
    train_img_dir.mkdir(parents=True, exist_ok=True)
    train_mask_dir.mkdir(parents=True, exist_ok=True)

    # Process oil images
    processed_oil = 0
    for img_path in oil_images:
        img, mask = generate_oil_mask(str(img_path), target_size)
        if img is None:
            continue

        tag = f"oil_{processed_oil:05d}"
        cv2.imwrite(str(train_img_dir / f"{tag}.png"), img)
        cv2.imwrite(str(train_mask_dir / f"{tag}.png"), mask)
        processed_oil += 1

        if processed_oil % 100 == 0:
            logging.info(f"  Processed {processed_oil}/{len(oil_images)} oil patches")

    # Process no-oil images
    processed_nooil = 0
    for img_path in nooil_images:
        img, mask = generate_nooil_mask(str(img_path), target_size)
        if img is None:
            continue

        tag = f"nooil_{processed_nooil:05d}"
        cv2.imwrite(str(train_img_dir / f"{tag}.png"), img)
        cv2.imwrite(str(train_mask_dir / f"{tag}.png"), mask)
        processed_nooil += 1

        if processed_nooil % 100 == 0:
            logging.info(f"  Processed {processed_nooil}/{len(nooil_images)} no-oil patches")

    total = processed_oil + processed_nooil
    logging.info(f"\nDataset preparation complete!")
    logging.info(f"  Total samples:  {total}")
    logging.info(f"  Oil patches:    {processed_oil}")
    logging.info(f"  No-oil patches: {processed_nooil}")
    logging.info(f"  Images dir:     {train_img_dir}")
    logging.info(f"  Masks dir:      {train_mask_dir}")
    logging.info(f"\nTo train the model:")
    logging.info(f"  python train.py --epochs 20 --batch-size 8 --model unet")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare PANGAEA SAR dataset for segmentation training"
    )
    parser.add_argument(
        "--input-dir", "-i", type=str, default="data/pangaea_raw",
        help="Input directory containing oil/ and no_oil/ subdirectories"
    )
    parser.add_argument(
        "--output-dir", "-o", type=str, default="data",
        help="Output directory for prepared dataset (default: data/)"
    )
    parser.add_argument(
        "--size", "-s", type=int, default=256,
        help="Target image size (square, default: 256)"
    )
    parser.add_argument(
        "--val-split", type=float, default=0.15,
        help="Validation split ratio (default: 0.15)"
    )
    args = parser.parse_args()

    prepare_dataset(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        target_size=(args.size, args.size),
        val_split=args.val_split,
    )


if __name__ == "__main__":
    main()
