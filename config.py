# file: config.py
"""
Centralized configuration for SAR Oil Spill Detection System.

All project-wide constants, model parameters, preprocessing defaults,
and path configurations are defined here. Import from this module
instead of hardcoding values.
"""
import os
from pathlib import Path

# ── Project Paths ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_IMAGES_DIR = DATA_DIR / "train_images"
TRAIN_MASKS_DIR = DATA_DIR / "train_masks"
COASTLINE_SHP = DATA_DIR / "coastline" / "ne_10m_coastline.shp"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

# ── Model Configuration ───────────────────────────────────────────────
AVAILABLE_MODELS = {
    "unet": {
        "display_name": "U-Net",
        "description": "Standard U-Net with skip connections. Fast inference, good baseline.",
        "class": "UNet",
        "module": "models.unet_model",
        "params": {"n_channels": 1, "n_classes": 2, "bilinear": True},
    },
    "deeplab": {
        "display_name": "DeepLabV3",
        "description": "DeepLabV3-ResNet50 with atrous spatial pyramid pooling. Higher accuracy.",
        "class": "create_deeplabv3",
        "module": "models.deeplab_model",
        "params": {"n_classes": 2, "n_channels": 1},
    },
    "attention_unet": {
        "display_name": "Attention U-Net",
        "description": "U-Net with CBAM attention gates. Best for subtle spill boundaries.",
        "class": "AttentionUNet",
        "module": "models.attention_unet",
        "params": {"n_channels": 1, "n_classes": 2, "base_filters": 64, "dropout": 0.1},
    },
}

N_CLASSES = 2
N_CHANNELS = 1
TARGET_SIZE = (256, 256)

# ── Training Defaults ─────────────────────────────────────────────────
TRAIN_DEFAULTS = {
    "epochs": 20,
    "batch_size": 8,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "val_percent": 0.15,
    "class_weights": [1.0, 5.0],  # [background, oil]
    "scheduler_patience": 3,
    "scheduler_factor": 0.5,
}

# ── Preprocessing Configuration ───────────────────────────────────────
PREPROCESS = {
    "lee_filter_size": 7,
    "frost_filter_size": 5,
    "frost_damping": 2.0,
    "clahe_clip_limit": 3.0,
    "clahe_grid_size": (8, 8),
    "default_pipeline": ["lee_filter", "clahe", "resize", "normalize"],
}

# ── Mask Refinement ────────────────────────────────────────────────────
REFINEMENT = {
    "min_area_threshold": 50,
    "morph_kernel_size": 3,
    "morph_iterations": 2,
}

# ── Severity Classification Thresholds ─────────────────────────────────
SEVERITY = {
    "area_thresholds_km2": [0.01, 0.1, 1.0, 10.0],     # [minimal, low, moderate, high, critical]
    "coast_thresholds_km": [100.0, 50.0, 20.0, 5.0],    # distance brackets
    "weights": {
        "area": 0.35,
        "coast_distance": 0.30,
        "num_spills": 0.15,
        "density": 0.20,
    },
    "levels": ["MINIMAL", "LOW", "MODERATE", "HIGH", "CRITICAL"],
    "colors": {
        "MINIMAL": "#4CAF50",
        "LOW": "#8BC34A",
        "MODERATE": "#FFC107",
        "HIGH": "#FF9800",
        "CRITICAL": "#F44336",
    },
}

# ── Web Application ────────────────────────────────────────────────────
WEBAPP = {
    "host": "0.0.0.0",
    "port": 5000,
    "debug": True,
    "max_upload_mb": 500,
    "allowed_extensions": {"tif", "tiff", "png", "jpg", "jpeg"},
    "default_map_center": [28.0, -90.0],
    "default_map_zoom": 5,
    "default_bounds": [-90.0, 25.44, -87.44, 28.0],
}

# ── Pixel Resolution Fallback ──────────────────────────────────────────
DEFAULT_PIXEL_RESOLUTION_M = 10  # meters per pixel when no CRS available
