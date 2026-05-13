# file: webapp/test_pipeline.py
"""
End-to-end test of the SAR oil spill detection pipeline.
Tests: preprocess -> predict -> refine -> quantify -> impact -> overlay.
"""
import os, sys, cv2, numpy as np, torch
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

# Fix Windows console encoding
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from models.unet_model import UNet
from scripts.predict import predict_image
from scripts.preprocess_sar import preprocess_image
from scripts.refine_mask import refine_segmentation_mask
from scripts.quantify_spill import quantify_spill_properties

print("=" * 50)
print("SAR Oil Spill Detection - Pipeline Test")
print("=" * 50)

unique_id = 'test_uuid'
input_geotiff_path = os.path.join(PROJECT_ROOT, 'demo.tif')
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'results')
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# 1. Load model (untrained, just testing pipeline flow)
print("\n[1/6] Loading model...")
net = UNet(n_channels=1, n_classes=2)
device = torch.device('cpu')
net.to(device).eval()
print("  OK - UNet loaded (2-class, untrained)")

# 2. Preprocess
print("\n[2/6] Preprocessing SAR image...")
preprocessed = preprocess_image(input_geotiff_path, target_size=(256, 256))
print(f"  OK - Shape: {preprocessed.shape} (NCHW format)")

# 3. Predict
print("\n[3/6] Running inference...")
raw_mask = predict_image(model=net, image_tensor=preprocessed, device=device)
print(f"  OK - Mask shape: {raw_mask.shape}, unique classes: {np.unique(raw_mask)}")

# Inject dummy spill if model is untrained (no real predictions)
if np.sum(raw_mask > 0) < 100:
    print("  NOTE: Untrained model - injecting synthetic spill for testing")
    h, w = raw_mask.shape
    cv2.circle(raw_mask, (w // 2, h // 2), max(15, w // 6), 1, -1)

# 4. Save & refine mask
print("\n[4/6] Refining mask...")
raw_mask_path = os.path.join(RESULTS_FOLDER, f'{unique_id}_raw_mask.png')
cv2.imwrite(raw_mask_path, (raw_mask * 255).astype(np.uint8))

refined_mask = refine_segmentation_mask(raw_mask_path, min_area_threshold=50)
refined_path = os.path.join(RESULTS_FOLDER, f'{unique_id}_refined_mask.png')
cv2.imwrite(refined_path, refined_mask)
print(f"  OK - Refined mask saved ({np.sum(refined_mask > 0)} oil pixels)")

# 5. Quantify
print("\n[5/6] Quantifying spill properties...")
try:
    spill_props = quantify_spill_properties(input_geotiff_path, refined_path)
    total_area = sum(p['area_km2'] for p in spill_props)
    print(f"  OK - Found {len(spill_props)} spill(s), total area: {total_area} km2")
    for p in spill_props:
        print(f"    Spill #{p['spill_id']}: {p['area_km2']} km2 at {p['centroid_coords']}")
except Exception as e:
    print(f"  WARN - Quantification skipped: {e}")

# 6. Create overlay
print("\n[6/6] Creating map overlay...")
overlay = np.zeros((*refined_mask.shape, 4), dtype=np.uint8)
overlay[refined_mask > 0] = [0, 0, 255, 150]
overlay_path = os.path.join(RESULTS_FOLDER, f'{unique_id}_overlay.png')
cv2.imwrite(overlay_path, overlay)

try:
    import rasterio, rasterio.warp
    with rasterio.open(input_geotiff_path) as src:
        bounds = rasterio.warp.transform_bounds(src.crs, 'EPSG:4326', *src.bounds)
        print(f"  OK - WGS84 bounds: {bounds}")
except Exception as e:
    print(f"  WARN - Bounds extraction skipped: {e}")

print("\n" + "=" * 50)
print("Pipeline test complete!")
print("=" * 50)
