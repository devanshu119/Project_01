# file: scripts/preprocess_sar.py
"""
Advanced SAR Image Preprocessing Pipeline.

Implements multiple speckle reduction and contrast enhancement techniques
for Synthetic Aperture Radar (SAR) oil spill detection:

Filters:
    - Lee Filter: Adaptive filter preserving edges while reducing speckle
    - Frost Filter: Exponentially weighted adaptive filter (advanced)
    - CLAHE: Contrast Limited Adaptive Histogram Equalization

Output format: PyTorch-native NCHW tensor (1, 1, H, W) as float32.
"""

import numpy as np
from scipy.ndimage import uniform_filter, variance


def lee_filter(img: np.ndarray, size: int = 7) -> np.ndarray:
    """
    Apply a Lee filter for speckle noise reduction.
    The Lee filter is an adaptive filter that preserves edges while smoothing noise.
    
    Args:
        img: Input image as a NumPy array.
        size: The size of the filter window (e.g., 7 for a 7x7 window).
        
    Returns:
        The filtered image.
    """
    img = img.astype(np.float64)
    img_mean = uniform_filter(img, (size, size))
    img_sqr_mean = uniform_filter(img**2, (size, size))
    img_variance = img_sqr_mean - img_mean**2
    overall_variance = variance(img)
    img_weights = img_variance / (img_variance + overall_variance)
    filtered_img = img_mean + img_weights * (img - img_mean)
    return filtered_img


def frost_filter(img: np.ndarray, size: int = 5, damping: float = 2.0) -> np.ndarray:
    """
    Apply a Frost filter for speckle noise reduction.
    
    The Frost filter uses an exponentially decaying kernel weighted by
    local statistics. More effective than Lee filter for heterogeneous scenes.
    
    Args:
        img: Input image as a NumPy array.
        size: The size of the filter window.
        damping: Damping factor controlling the exponential decay.
        
    Returns:
        The filtered image.
    """
    img = img.astype(np.float64)
    half = size // 2
    padded = np.pad(img, half, mode='reflect')
    output = np.zeros_like(img)
    
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            window = padded[i:i + size, j:j + size]
            local_mean = window.mean()
            local_var = window.var()
            
            if local_mean == 0:
                output[i, j] = 0
                continue
            
            # Coefficient of variation
            ci = np.sqrt(local_var) / local_mean if local_mean > 0 else 0
            
            # Create distance matrix
            y, x = np.ogrid[-half:half + 1, -half:half + 1]
            dist = np.sqrt(x**2 + y**2)
            
            # Exponential weights
            weights = np.exp(-damping * ci * dist)
            weights_sum = weights.sum()
            
            if weights_sum > 0:
                output[i, j] = (window * weights).sum() / weights_sum
            else:
                output[i, j] = local_mean
    
    return output


def frost_filter_fast(img: np.ndarray, size: int = 5, damping: float = 2.0) -> np.ndarray:
    """
    Fast approximation of the Frost filter using uniform filter statistics.
    Uses vectorized operations for practical runtime on large images.
    """
    img = img.astype(np.float64)
    local_mean = uniform_filter(img, size)
    local_sqr_mean = uniform_filter(img**2, size)
    local_var = local_sqr_mean - local_mean**2
    local_var = np.maximum(local_var, 0)
    
    ci = np.where(local_mean > 0, np.sqrt(local_var) / local_mean, 0)
    
    # Adaptive weighting between local mean and original pixel
    alpha = np.exp(-damping * ci)
    alpha = np.clip(alpha, 0, 1)
    
    filtered = alpha * img + (1 - alpha) * local_mean
    return filtered


def apply_clahe(img: np.ndarray, clip_limit: float = 3.0, 
                grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    
    Superior to standard histogram equalization as it:
    - Operates on local tiles, adapting to regional contrast
    - Clips histogram peaks to prevent noise amplification
    - Particularly effective for SAR images with varying backscatter
    
    Args:
        img: Input image (will be converted to uint8 for CLAHE).
        clip_limit: Threshold for contrast limiting.
        grid_size: Size of grid for histogram equalization.
        
    Returns:
        CLAHE-enhanced image as float64.
    """
    import cv2
    
    # Normalize to 0-255 uint8 for CLAHE
    img_norm = img - img.min()
    max_val = img_norm.max()
    if max_val > 0:
        img_uint8 = (img_norm / max_val * 255).astype(np.uint8)
    else:
        img_uint8 = np.zeros_like(img, dtype=np.uint8)
    
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    enhanced = clahe.apply(img_uint8)
    
    return enhanced.astype(np.float64) / 255.0


def load_image(input_path: str) -> np.ndarray:
    """
    Load an image from file, supporting both standard formats and GeoTIFFs.

    Args:
        input_path: Path to the image file.

    Returns:
        Grayscale image as float64 array.
    """
    path_lower = input_path.lower()

    # Try GeoTIFF via rasterio first for .tif/.tiff
    if path_lower.endswith(('.tif', '.tiff')):
        try:
            import rasterio
            with rasterio.open(input_path) as src:
                image = src.read(1).astype(np.float64)
                return image
        except Exception:
            pass  # Fall through to skimage

    # Standard image formats
    from skimage import io
    try:
        image = io.imread(input_path, as_gray=True)
        return image.astype(np.float64)
    except Exception as e:
        raise RuntimeError(f"Error loading image at {input_path}: {e}")


def preprocess_image(input_path: str, target_size: tuple = (256, 256),
                     pipeline: list = None) -> np.ndarray:
    """
    Main function to execute the full preprocessing pipeline on a single SAR image.
    
    Pipeline steps (configurable):
    1. Load the image and convert to grayscale float.
    2. Apply speckle reduction filter (Lee or Frost).
    3. Enhance contrast (CLAHE or histogram equalization).
    4. Resize the image to model input dimensions.
    5. Normalize pixel values to [0, 1].
    6. Reshape to PyTorch NCHW format: (1, 1, H, W).
    
    Args:
        input_path: File path to the input SAR image.
        target_size: Target (height, width) for model input.
        pipeline: List of steps. Default: ["lee_filter", "clahe", "resize", "normalize"]
                  Options: "lee_filter", "frost_filter", "clahe", "equalize_hist",
                           "resize", "normalize"
    Returns:
        Preprocessed image tensor of shape (1, 1, H, W) in NCHW format.
    """
    from skimage import transform, exposure

    if pipeline is None:
        pipeline = ["lee_filter", "clahe", "resize", "normalize"]

    # 1. Load image
    image = load_image(input_path)

    # 2-3. Apply pipeline steps
    for step in pipeline:
        if step == "lee_filter":
            image = lee_filter(image, size=7)
        elif step == "frost_filter":
            image = frost_filter_fast(image, size=5, damping=2.0)
        elif step == "clahe":
            image = apply_clahe(image, clip_limit=3.0, grid_size=(8, 8))
        elif step == "equalize_hist":
            image = exposure.equalize_hist(image)
        elif step == "resize":
            image = transform.resize(image, target_size, anti_aliasing=True)
        elif step == "normalize":
            image = np.clip(image, 0.0, 1.0)

    # Ensure resize and normalize are applied even if not in pipeline
    if image.shape[:2] != target_size:
        image = transform.resize(image, target_size, anti_aliasing=True)
    image = np.clip(image, 0.0, 1.0)

    # 4. Reshape to NCHW
    model_input = image[np.newaxis, np.newaxis, :, :]  # (1, 1, H, W)
    return model_input.astype(np.float32)