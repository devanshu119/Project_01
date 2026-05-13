# file: scripts/predict.py
"""
Unified prediction module for SAR oil spill segmentation.

This is the single source of truth for inference. Used by:
    - CLI: python -m scripts.predict -i image.tif -c checkpoint.pth -m unet
    - Webapp: from scripts.predict import load_model, predict_image
"""
import argparse, time
import torch
import cv2
import numpy as np
from pathlib import Path
from collections import OrderedDict

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.unet_model import UNet
from models.deeplab_model import create_deeplabv3
from models.attention_unet import AttentionUNet
from scripts.preprocess_sar import preprocess_image
from scripts.refine_mask import refine_segmentation_mask


def load_model(checkpoint_path: str, model_name: str, n_classes: int = 2,
               n_channels: int = 1, device="cpu"):
    """Load a trained PyTorch model (UNet, DeepLab, or Attention UNet)."""
    if model_name.lower() == "unet":
        model = UNet(n_channels=n_channels, n_classes=n_classes)
    elif model_name.lower() == "deeplab":
        model = create_deeplabv3(n_classes=n_classes, n_channels=n_channels)
    elif model_name.lower() == "attention_unet":
        model = AttentionUNet(n_channels=n_channels, n_classes=n_classes)
    else:
        raise ValueError("Invalid model. Choose 'unet', 'deeplab', or 'attention_unet'.")

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_image(model, image_tensor: np.ndarray, device="cpu") -> np.ndarray:
    """
    Run inference on a preprocessed SAR image.

    Args:
        model: Trained PyTorch segmentation model.
        image_tensor: Preprocessed image, shape (1, 1, H, W) NCHW format.
        device: Device string.

    Returns:
        Segmentation mask as numpy array, shape (H, W), dtype uint8.
    """
    tensor = torch.from_numpy(image_tensor).to(device, dtype=torch.float32)

    with torch.no_grad():
        outputs = model(tensor)
        if isinstance(outputs, (dict, OrderedDict)):
            outputs = outputs["out"]
        preds = torch.argmax(outputs, dim=1).squeeze(0).cpu().numpy()

    return preds.astype(np.uint8)


def predict_image_with_confidence(model, image_tensor: np.ndarray, device="cpu"):
    """
    Run inference and return both mask and confidence map.

    Returns:
        tuple: (mask, confidence_map, inference_time_ms)
            - mask: (H, W) uint8 class indices
            - confidence_map: (H, W) float32 confidence values [0, 1]
            - inference_time_ms: float inference time in milliseconds
    """
    tensor = torch.from_numpy(image_tensor).to(device, dtype=torch.float32)

    start = time.time()
    with torch.no_grad():
        outputs = model(tensor)
        if isinstance(outputs, (dict, OrderedDict)):
            outputs = outputs["out"]

        probs = torch.softmax(outputs, dim=1)
        confidence, preds = torch.max(probs, dim=1)

        mask = preds.squeeze(0).cpu().numpy().astype(np.uint8)
        conf_map = confidence.squeeze(0).cpu().numpy().astype(np.float32)

    inference_time = (time.time() - start) * 1000

    return mask, conf_map, round(inference_time, 2)


def predict_from_file(input_path: str, checkpoint_path: str, model_name: str = "unet",
                      n_classes: int = 2, target_size: tuple = (256, 256),
                      device: str = None, refine: bool = True) -> dict:
    """Complete prediction pipeline from file path to results."""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_model(checkpoint_path, model_name, n_classes=n_classes,
                       n_channels=1, device=device)
    preprocessed = preprocess_image(input_path, target_size=target_size)
    raw_mask, confidence_map, inference_time = predict_image_with_confidence(
        model, preprocessed, device=device)

    result = {
        'raw_mask': raw_mask,
        'refined_mask': None,
        'confidence_map': confidence_map,
        'inference_time_ms': inference_time,
        'model_name': model_name,
    }

    if refine:
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            tmp_path = tmp.name
            mask_save = (raw_mask * 255).astype(np.uint8)
            cv2.imwrite(tmp_path, mask_save)
        try:
            refined = refine_segmentation_mask(tmp_path, min_area_threshold=50)
            result['refined_mask'] = refined
        finally:
            os.unlink(tmp_path)

    return result


def main():
    parser = argparse.ArgumentParser(description="Run inference with a trained PyTorch model")
    parser.add_argument("-i", "--input", required=True, help="Path to input SAR image")
    parser.add_argument("-c", "--checkpoint", required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("-m", "--model", choices=["unet", "deeplab", "attention_unet"],
                        default="unet", help="Model type")
    parser.add_argument("-o", "--output", required=True, help="Path to save the predicted mask")
    parser.add_argument("--n-classes", type=int, default=2)
    parser.add_argument("--refine", action="store_true", help="Apply mask refinement")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    result = predict_from_file(
        input_path=args.input, checkpoint_path=args.checkpoint,
        model_name=args.model, n_classes=args.n_classes,
        device=str(device), refine=args.refine,
    )

    mask_save = (result['raw_mask'] * 255).astype(np.uint8)
    cv2.imwrite(args.output, mask_save)
    print(f"Raw mask saved at {args.output}")
    print(f"Inference time: {result['inference_time_ms']:.2f} ms")

    if result['refined_mask'] is not None:
        refined_path = str(Path(args.output).with_name("refined_" + Path(args.output).name))
        cv2.imwrite(refined_path, result['refined_mask'])
        print(f"Refined mask saved at {refined_path}")


if __name__ == "__main__":
    main()
