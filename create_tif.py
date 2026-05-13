import numpy as np
import rasterio
from rasterio.transform import from_origin
import cv2
import os

"""
Create a demo GeoTIFF file for testing the oil spill detection pipeline.

Generates a realistic-looking SAR image with a synthetic oil spill
region and proper georeferencing (WGS84 coordinates in the Gulf of Mexico).
"""

tif_path = 'demo.tif'

# Check if a real SAR image exists to convert
jpg_path = 'data/test_images/sar_1.jpg'

if os.path.exists(jpg_path):
    img = cv2.imread(jpg_path, cv2.IMREAD_GRAYSCALE)
    print(f"Created demo.tif from {jpg_path}")
else:
    # Generate a synthetic SAR-like image with an oil spill
    print("Generating synthetic SAR image with oil spill...")
    size = 256
    
    # Rayleigh-distributed speckle noise (realistic for SAR)
    img = np.random.rayleigh(scale=80, size=(size, size))
    img = np.clip(img, 0, 255).astype(np.uint8)
    
    # Add a dark elliptical region simulating an oil spill
    Y, X = np.ogrid[:size, :size]
    cx, cy, rx, ry = 128, 128, 50, 30
    angle = 30
    cos_a, sin_a = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    X_rot = (X - cx) * cos_a + (Y - cy) * sin_a
    Y_rot = -(X - cx) * sin_a + (Y - cy) * cos_a
    ellipse = (X_rot / rx) ** 2 + (Y_rot / ry) ** 2 <= 1.0
    img[ellipse] = np.random.randint(10, 30, size=img[ellipse].shape)
    
    # Add a second smaller spill
    cx2, cy2, rx2, ry2 = 180, 80, 25, 15
    X_rot2 = (X - cx2) * cos_a + (Y - cy2) * sin_a
    Y_rot2 = -(X - cx2) * sin_a + (Y - cy2) * cos_a
    ellipse2 = (X_rot2 / rx2) ** 2 + (Y_rot2 / ry2) ** 2 <= 1.0
    img[ellipse2] = np.random.randint(10, 25, size=img[ellipse2].shape)

h, w = img.shape

# Gulf of Mexico coordinates for the demo
transform = from_origin(-90.0, 28.0, 0.01, 0.01)

with rasterio.open(
    tif_path, 'w', driver='GTiff',
    height=h, width=w, count=1,
    dtype=img.dtype, crs='EPSG:4326',
    transform=transform,
) as dst:
    dst.write(img, 1)

print(f"demo.tif created successfully ({h}x{w} pixels)")
print(f"  Location: Gulf of Mexico (28°N, 90°W)")
print(f"  CRS: EPSG:4326 (WGS84)")
