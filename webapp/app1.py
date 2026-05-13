# file: webapp/app1.py
"""
Flask web application for SAR Oil Spill Detection System.
Conference-grade backend with full inference pipeline:
    preprocess -> predict -> refine -> quantify -> severity -> visualize

Endpoints:
    GET  /                  - Main dashboard
    POST /predict           - Full analysis pipeline
    POST /compare           - Side-by-side model comparison
    GET  /api/models        - Available models metadata
    POST /api/temporal      - Temporal analysis (simulated)
"""
import os, sys, uuid, cv2, json, time
import numpy as np
import torch
from flask import Flask, request, render_template, jsonify, url_for
from werkzeug.utils import secure_filename
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

from scripts.preprocess_sar import preprocess_image
from scripts.predict import load_model, predict_image, predict_image_with_confidence
from scripts.refine_mask import refine_segmentation_mask
from scripts.quantify_spill import quantify_spill_properties
from scripts.severity_classifier import classify_severity

# --- Configuration ---
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'results')
ALLOWED_EXTENSIONS = {'tif', 'tiff', 'png', 'jpg', 'jpeg'}
N_CLASSES = 2
TARGET_SIZE = (256, 256)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
models_cache = {}

# Analysis history (session-based, in-memory)
analysis_history = []

MODEL_INFO = {
    "unet": {"display_name": "U-Net", "description": "Standard encoder-decoder with skip connections. Fast inference, good baseline.", "params": "~13M"},
    "deeplab": {"display_name": "DeepLabV3-ResNet50", "description": "Atrous Spatial Pyramid Pooling with ResNet50 backbone. Higher accuracy on complex scenes.", "params": "~40M"},
    "attention_unet": {"display_name": "Attention U-Net + CBAM", "description": "U-Net with Channel & Spatial Attention gates. Best for subtle spill boundaries.", "params": "~35M"},
}


def get_model(model_name: str):
    """Load and cache a model."""
    if model_name in models_cache:
        return models_cache[model_name]

    search_paths = [
        os.path.join(PROJECT_ROOT, 'saved_models', 'best_model.pth'),
        os.path.join(PROJECT_ROOT, 'saved_models', 'best_models.pth'),
        os.path.join(PROJECT_ROOT, 'checkpoints', f'{model_name}_epoch20.pth'),
        os.path.join(PROJECT_ROOT, 'checkpoints', f'{model_name}_epoch1.pth'),
    ]

    checkpoint_path = None
    for p in search_paths:
        if os.path.exists(p):
            checkpoint_path = p
            break

    if checkpoint_path is None:
        print(f"Warning: No checkpoint found for {model_name}. Using untrained model.")
        from models.unet_model import UNet
        from models.deeplab_model import create_deeplabv3
        from models.attention_unet import AttentionUNet
        if model_name == 'unet':
            model = UNet(n_channels=1, n_classes=N_CLASSES)
        elif model_name == 'attention_unet':
            model = AttentionUNet(n_channels=1, n_classes=N_CLASSES)
        else:
            model = create_deeplabv3(n_classes=N_CLASSES, n_channels=1)
        model.to(device).eval()
        models_cache[model_name] = model
        return model

    try:
        model = load_model(checkpoint_path, model_name, n_classes=N_CLASSES,
                           n_channels=1, device=str(device))
        models_cache[model_name] = model
        print(f"Model '{model_name}' loaded from {checkpoint_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}. Using untrained model.")
        from models.unet_model import UNet
        model = UNet(n_channels=1, n_classes=N_CLASSES)
        model.to(device).eval()
        models_cache[model_name] = model
        return model


get_model('unet')


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def run_analysis_pipeline(input_path, model_name, unique_id):
    """Core analysis pipeline — shared by /predict and /compare."""
    pipeline_start = time.time()

    # 1. Preprocess
    preprocessed = preprocess_image(input_path, target_size=TARGET_SIZE)

    # 2. Inference with confidence
    model = get_model(model_name)
    raw_mask, confidence_map, inference_time_ms = predict_image_with_confidence(
        model, preprocessed, device=str(device))

    # 3. Save raw mask
    raw_mask_scaled = (raw_mask * 255).astype(np.uint8)
    raw_mask_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_raw.png')
    cv2.imwrite(raw_mask_path, raw_mask_scaled)

    # 4. Refine mask
    refined_mask = refine_segmentation_mask(raw_mask_path, min_area_threshold=50)
    refined_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_refined.png')
    cv2.imwrite(refined_path, refined_mask)

    # 5. Quantify spill
    spill_props = []
    total_area_km2 = 0.0
    num_spills = 0
    distance_to_coast_km = 0.0
    is_geotiff = input_path.lower().endswith(('.tif', '.tiff'))

    if is_geotiff:
        try:
            spill_props = quantify_spill_properties(input_path, refined_path)
            total_area_km2 = sum(p['area_km2'] for p in spill_props)
            num_spills = len(spill_props)
        except Exception as e:
            print(f"Quantification warning: {e}")

    if num_spills == 0:
        from skimage.measure import label
        labeled = label(refined_mask > 0)
        num_spills = labeled.max()
        oil_pixels = np.sum(refined_mask > 0)
        total_area_km2 = round(oil_pixels * 100 / 1_000_000, 4)

    # 6. Distance to coast
    coastline_path = os.path.join(PROJECT_ROOT, 'data', 'coastline', 'ne_10m_coastline.shp')
    if is_geotiff and os.path.exists(coastline_path) and num_spills > 0:
        try:
            from scripts.calculate_impact import calculate_distance_to_coast
            impact = calculate_distance_to_coast(input_path, refined_path, coastline_path)
            if impact is not None and len(impact) > 0:
                distance_to_coast_km = round(impact['distance_to_coast_km'].min(), 2)
        except Exception as e:
            print(f"Impact calculation warning: {e}")

    # 7. Severity classification
    total_pixels = refined_mask.shape[0] * refined_mask.shape[1]
    oil_pixel_ratio = np.sum(refined_mask > 0) / total_pixels if total_pixels > 0 else 0
    severity = classify_severity(
        total_area_km2=total_area_km2,
        distance_to_coast_km=distance_to_coast_km if distance_to_coast_km > 0 else 999.0,
        num_spills=int(num_spills),
        oil_pixel_ratio=float(oil_pixel_ratio),
    )

    # 8. Mean confidence score
    oil_mask_bool = refined_mask > 0
    mean_confidence = float(np.mean(confidence_map[oil_mask_bool]) * 100) if np.any(oil_mask_bool) else 0.0

    # 9. Create overlay
    overlay = np.zeros((*refined_mask.shape, 4), dtype=np.uint8)
    overlay[refined_mask > 0] = [0, 0, 255, 170]
    overlay_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_overlay.png')
    cv2.imwrite(overlay_path, overlay)

    # 10. Save confidence heatmap
    conf_vis = (confidence_map * 255).astype(np.uint8)
    conf_colored = cv2.applyColorMap(conf_vis, cv2.COLORMAP_JET)
    conf_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_confidence.png')
    cv2.imwrite(conf_path, conf_colored)

    # 11. Get bounds
    wgs84_bounds = [-90.0, 25.44, -87.44, 28.0]
    if is_geotiff:
        try:
            import rasterio, rasterio.warp
            with rasterio.open(input_path) as src:
                wgs84_bounds = list(rasterio.warp.transform_bounds(src.crs, 'EPSG:4326', *src.bounds))
        except Exception:
            pass

    leaflet_bounds = [[wgs84_bounds[1], wgs84_bounds[0]], [wgs84_bounds[3], wgs84_bounds[2]]]
    pipeline_time = round((time.time() - pipeline_start) * 1000, 1)

    return {
        'success': True,
        'mask_image_url': url_for('static', filename=f'results/{unique_id}_overlay.png'),
        'confidence_image_url': url_for('static', filename=f'results/{unique_id}_confidence.png'),
        'bounds': leaflet_bounds,
        'analysis': {
            'spill_area_km2': round(total_area_km2, 4),
            'distance_to_coast_km': distance_to_coast_km,
            'num_spills': int(num_spills),
            'model_used': model_name,
            'model_display_name': MODEL_INFO.get(model_name, {}).get('display_name', model_name),
            'inference_time_ms': inference_time_ms,
            'pipeline_time_ms': pipeline_time,
            'confidence_pct': round(mean_confidence, 1),
            'oil_coverage_pct': round(oil_pixel_ratio * 100, 2),
        },
        'severity': severity,
    }


@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Full analysis pipeline."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if not file or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use .tif, .tiff, .png, .jpg'}), 400

    model_name = request.form.get('model', 'unet').lower()
    if model_name not in ('unet', 'deeplab', 'attention_unet'):
        model_name = 'unet'

    unique_id = str(uuid.uuid4())[:8]
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{unique_id}_{filename}')
    file.save(input_path)

    try:
        result = run_analysis_pipeline(input_path, model_name, unique_id)
        result['id'] = unique_id
        analysis_history.insert(0, {
            'id': unique_id, 'model': model_name,
            'area': result['analysis']['spill_area_km2'],
            'severity': result['severity']['level'],
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        })
        if len(analysis_history) > 20:
            analysis_history.pop()
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500
    finally:
        if os.path.exists(input_path):
            try: os.remove(input_path)
            except Exception: pass


@app.route('/compare', methods=['POST'])
def compare_models():
    """Run two models on the same image for comparison."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    model_a = request.form.get('model_a', 'unet').lower()
    model_b = request.form.get('model_b', 'deeplab').lower()

    unique_id = str(uuid.uuid4())[:8]
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{unique_id}_{filename}')
    file.save(input_path)

    try:
        result_a = run_analysis_pipeline(input_path, model_a, f'{unique_id}_a')
        # Re-save file since pipeline may delete it
        if not os.path.exists(input_path):
            file.seek(0)
            file.save(input_path)
        result_b = run_analysis_pipeline(input_path, model_b, f'{unique_id}_b')

        return jsonify({
            'success': True,
            'model_a': result_a,
            'model_b': result_b,
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Comparison failed: {str(e)}'}), 500
    finally:
        if os.path.exists(input_path):
            try: os.remove(input_path)
            except Exception: pass


@app.route('/api/models', methods=['GET'])
def get_models():
    """Return available models metadata."""
    return jsonify(MODEL_INFO)


@app.route('/api/temporal', methods=['POST'])
def temporal_analysis():
    """Run temporal analysis (simulated from single image)."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    unique_id = str(uuid.uuid4())[:8]
    filename = secure_filename(file.filename)
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f'{unique_id}_{filename}')
    file.save(input_path)

    try:
        # Run prediction first to get a mask
        model = get_model('unet')
        preprocessed = preprocess_image(input_path, target_size=TARGET_SIZE)
        raw_mask = predict_image(model, preprocessed, device=str(device))
        raw_mask_scaled = (raw_mask * 255).astype(np.uint8)
        mask_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_temp_mask.png')
        cv2.imwrite(mask_path, raw_mask_scaled)

        refined = refine_segmentation_mask(mask_path, min_area_threshold=50)
        refined_path = os.path.join(app.config['RESULTS_FOLDER'], f'{unique_id}_temp_refined.png')
        cv2.imwrite(refined_path, refined)

        from scripts.temporal_analysis import simulate_temporal_from_single
        temporal_result = simulate_temporal_from_single(refined_path, num_frames=6)

        return jsonify({'success': True, 'temporal': temporal_result})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Temporal analysis failed: {str(e)}'}), 500
    finally:
        if os.path.exists(input_path):
            try: os.remove(input_path)
            except Exception: pass


@app.route('/api/history', methods=['GET'])
def get_history():
    return jsonify(analysis_history)


if __name__ == '__main__':
    app.run(debug=True, port=5000)