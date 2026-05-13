# file: utils/data_loading.py
import logging
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torch
import torchvision.transforms.functional as TF
import random


class OilSpillDataset(Dataset):
    """
    Dataset for SAR oil spill segmentation.

    Expects:
        - images_dir: folder of grayscale SAR images (any common format)
        - masks_dir:  folder of matching masks (same stem name)
          Mask pixel values: 0 = background, 1 or 255 = oil spill

    Returns:
        (image_tensor, mask_tensor) where
            image_tensor: (1, H, W) float32 in [0, 1]
            mask_tensor:  (H, W)    int64   in {0, 1}
    """

    def __init__(self, images_dir: Path, masks_dir: Path, scale: float = 1.0,
                 target_size: tuple = (256, 256), augment: bool = False):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.scale = scale
        self.target_size = target_size
        self.augment = augment

        # collect all image stems (ignore extension)
        self.ids = sorted([p.stem for p in self.images_dir.glob("*.*")
                           if p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')])
        logging.info(f"Creating dataset with {len(self.ids)} examples")

        if not self.ids:
            raise RuntimeError(f"No input files found in {images_dir}")

    def __len__(self):
        return len(self.ids)

    def _apply_augmentation(self, img: Image.Image, mask: Image.Image):
        """Apply synchronized random augmentations to both image and mask."""
        # Random horizontal flip
        if random.random() > 0.5:
            img = TF.hflip(img)
            mask = TF.hflip(mask)

        # Random vertical flip
        if random.random() > 0.5:
            img = TF.vflip(img)
            mask = TF.vflip(mask)

        # Random rotation (0, 90, 180, 270 degrees)
        angle = random.choice([0, 90, 180, 270])
        if angle > 0:
            img = TF.rotate(img, angle)
            mask = TF.rotate(mask, angle)

        return img, mask

    def preprocess_mask(self, mask: Image.Image) -> torch.Tensor:
        """Convert mask image to class index tensor.

        Handles both formats:
            - Binary masks: 0/255 (from legacy data)
            - Class index masks: 0/1 (from PANGAEA prepared data)
        """
        mask = mask.resize(self.target_size, Image.NEAREST)
        mask_np = np.array(mask, dtype=np.uint8)

        # Normalize: anything > 127 → class 1 (oil), else class 0 (background)
        mask_np = np.where(mask_np > 127, 1, mask_np)
        # Clamp to valid class range
        mask_np = np.clip(mask_np, 0, 1)

        return torch.as_tensor(mask_np, dtype=torch.long)

    def preprocess_img(self, img: Image.Image) -> torch.Tensor:
        """Convert image to normalized float tensor."""
        img = img.convert("L")  # grayscale SAR
        img = img.resize(self.target_size, Image.BILINEAR)
        img_np = np.array(img, dtype=np.float32) / 255.0  # normalize to [0, 1]
        img_np = np.expand_dims(img_np, axis=0)  # (1, H, W)
        return torch.as_tensor(img_np, dtype=torch.float32)

    def __getitem__(self, idx):
        name = self.ids[idx]

        # robustly find matching image and mask regardless of extension
        img_file = next(self.images_dir.glob(f"{name}.*"))
        mask_file = next(self.masks_dir.glob(f"{name}.*"))

        img = Image.open(img_file).convert("L")
        mask = Image.open(mask_file).convert("L")

        # Apply augmentation before preprocessing (on PIL images)
        if self.augment:
            img, mask = self._apply_augmentation(img, mask)

        img_tensor = self.preprocess_img(img)
        mask_tensor = self.preprocess_mask(mask)

        return img_tensor, mask_tensor
