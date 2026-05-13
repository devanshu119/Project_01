# file: scripts/evaluate.py
"""
Model Evaluation Module for SAR Oil Spill Detection.

Computes comprehensive segmentation metrics:
    - Per-class and Mean IoU (mIoU)
    - Dice Coefficient (F1 for segmentation)
    - Pixel Accuracy
    - Precision / Recall per class
    - Confusion Matrix

Usage:
    python scripts/evaluate.py --checkpoint saved_models/best_model.pth --model unet
"""
import argparse, json, logging, os, sys, time
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.unet_model import UNet
from models.deeplab_model import create_deeplabv3
from models.attention_unet import AttentionUNet
from utils.data_loading import OilSpillDataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def compute_confusion_matrix(preds, targets, n_classes):
    """Compute NxN confusion matrix."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(targets.flatten(), preds.flatten()):
        cm[t, p] += 1
    return cm


def compute_metrics(preds, targets, n_classes):
    """Compute comprehensive segmentation metrics from predictions and targets."""
    cm = compute_confusion_matrix(preds, targets, n_classes)

    # Per-class metrics
    per_class = {}
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = cm.sum() - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        label = "background" if c == 0 else "oil_spill"
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "iou": round(iou, 4),
            "dice": round(dice, 4),
        }

    # Global metrics
    pixel_accuracy = np.diag(cm).sum() / cm.sum() if cm.sum() > 0 else 0.0
    ious = [per_class[k]["iou"] for k in per_class]
    dices = [per_class[k]["dice"] for k in per_class]

    return {
        "pixel_accuracy": round(float(pixel_accuracy), 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model(checkpoint_path, model_name, images_dir, masks_dir,
                   n_classes=2, target_size=(256, 256), batch_size=8, device=None):
    """
    Run full evaluation of a trained model on a dataset.

    Returns dict with all metrics and metadata.
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load model
    if model_name == "unet":
        model = UNet(n_channels=1, n_classes=n_classes)
    elif model_name == "deeplab":
        model = create_deeplabv3(n_classes=n_classes, n_channels=1)
    elif model_name == "attention_unet":
        model = AttentionUNet(n_channels=1, n_classes=n_classes)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        logging.info(f"Loaded checkpoint: {checkpoint_path}")
    else:
        logging.warning(f"No checkpoint at {checkpoint_path}, using untrained model")

    model.to(device).eval()

    # Load dataset
    dataset = OilSpillDataset(images_dir, masks_dir, target_size=target_size, augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_preds, all_targets = [], []
    total_inference_time = 0.0

    with torch.no_grad():
        for imgs, tgts in loader:
            imgs = imgs.to(device, dtype=torch.float32)

            start = time.time()
            out = model(imgs)
            total_inference_time += time.time() - start

            logits = out["out"] if isinstance(out, (dict, OrderedDict)) else out
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(tgts.numpy())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    metrics = compute_metrics(all_preds, all_targets, n_classes)
    metrics["model_name"] = model_name
    metrics["checkpoint"] = str(checkpoint_path)
    metrics["num_samples"] = len(dataset)
    metrics["total_inference_time_s"] = round(total_inference_time, 3)
    metrics["avg_inference_time_ms"] = round(total_inference_time / len(dataset) * 1000, 2)

    return metrics


def save_confusion_matrix_image(cm, output_path, class_names=None):
    """Save confusion matrix as an image using matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns

        if class_names is None:
            class_names = ["Background", "Oil Spill"]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(np.array(cm), annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        logging.info(f"Confusion matrix saved to {output_path}")
    except ImportError:
        logging.warning("matplotlib/seaborn not available, skipping confusion matrix image")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    parser.add_argument("--checkpoint", "-c", required=True, help="Path to checkpoint")
    parser.add_argument("--model", "-m", default="unet", choices=["unet", "deeplab", "attention_unet"])
    parser.add_argument("--images", default="data/train_images", help="Images directory")
    parser.add_argument("--masks", default="data/train_masks", help="Masks directory")
    parser.add_argument("--output", "-o", default="evaluation_report.json", help="Output JSON path")
    parser.add_argument("--batch-size", "-b", type=int, default=8)
    args = parser.parse_args()

    metrics = evaluate_model(
        checkpoint_path=args.checkpoint, model_name=args.model,
        images_dir=Path(args.images), masks_dir=Path(args.masks),
        batch_size=args.batch_size,
    )

    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=2)
    logging.info(f"Evaluation report saved to {args.output}")

    # Print summary
    print(f"\n{'='*50}")
    print(f"Model: {metrics['model_name']} | Samples: {metrics['num_samples']}")
    print(f"Pixel Accuracy: {metrics['pixel_accuracy']}")
    print(f"Mean IoU: {metrics['mean_iou']}")
    print(f"Mean Dice: {metrics['mean_dice']}")
    print(f"Avg Inference: {metrics['avg_inference_time_ms']} ms/image")
    for cls, m in metrics['per_class'].items():
        print(f"  {cls}: P={m['precision']} R={m['recall']} IoU={m['iou']} Dice={m['dice']}")
    print(f"{'='*50}")

    # Save confusion matrix image
    save_confusion_matrix_image(metrics['confusion_matrix'], args.output.replace('.json', '_cm.png'))
