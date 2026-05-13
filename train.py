# file: train.py
"""
Training script for SAR oil spill segmentation models.
Supports UNet, DeepLabV3, and Attention U-Net with:
    - Validation with IoU metrics
    - Dice + CrossEntropy combined loss
    - Best-model saving and per-epoch checkpoints
    - Training metrics logging to JSON

Usage:
    python train.py --epochs 20 --batch-size 8 --model unet
    python train.py --epochs 20 --batch-size 4 --model attention_unet
"""
import argparse, logging, json, time
from pathlib import Path
from collections import OrderedDict
import torch, torch.nn as nn, numpy as np
from torch import optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from models.unet_model import UNet
from models.deeplab_model import create_deeplabv3
from models.attention_unet import AttentionUNet
from utils.data_loading import OilSpillDataset


class DiceLoss(nn.Module):
    """Dice Loss for binary/multiclass segmentation.
    
    Optimizes the Dice coefficient directly, which is more robust
    to class imbalance than cross-entropy alone.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        targets_oh = torch.zeros_like(probs)
        targets_oh.scatter_(1, targets.unsqueeze(1), 1)

        dims = (0, 2, 3)
        intersection = (probs * targets_oh).sum(dims)
        cardinality = (probs + targets_oh).sum(dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    """Combined CrossEntropy + Dice loss for robust training."""
    def __init__(self, ce_weight=None, dice_weight=0.5, ce_w=0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=ce_weight)
        self.dice = DiceLoss()
        self.dice_w = dice_weight
        self.ce_w = ce_w

    def forward(self, logits, targets):
        return self.ce_w * self.ce(logits, targets) + self.dice_w * self.dice(logits, targets)


def compute_iou(preds, targets, n_classes):
    ious = {}
    for cls in range(n_classes):
        inter = ((preds == cls) & (targets == cls)).sum().float()
        union = ((preds == cls) | (targets == cls)).sum().float()
        ious[cls] = (inter / union).item() if union > 0 else float('nan')
    valid = [v for v in ious.values() if not np.isnan(v)]
    ious['mean'] = np.mean(valid) if valid else 0.0
    return ious


def validate(net, loader, criterion, device, n_classes):
    net.eval()
    val_loss, all_p, all_t = 0, [], []
    with torch.no_grad():
        for imgs, tgts in loader:
            imgs = imgs.to(device, dtype=torch.float32)
            tgts = tgts.to(device, dtype=torch.long)
            out = net(imgs)
            logits = out["out"] if isinstance(out, (dict, OrderedDict)) else out
            val_loss += criterion(logits, tgts).item() * imgs.shape[0]
            all_p.append(torch.argmax(logits, dim=1).cpu())
            all_t.append(tgts.cpu())
    return val_loss / len(loader.dataset), compute_iou(torch.cat(all_p), torch.cat(all_t), n_classes)


def train_net(dir_img, dir_mask, model_name, n_classes=2, epochs=20, batch_size=4,
              learning_rate=1e-4, val_percent=0.15, save_checkpoint=True,
              target_size=(256, 256), amp=False, loss_type="combined"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    if model_name.lower() == "unet":
        net = UNet(n_channels=1, n_classes=n_classes)
    elif model_name.lower() == "deeplab":
        net = create_deeplabv3(n_classes=n_classes, n_channels=1)
    elif model_name.lower() == "attention_unet":
        net = AttentionUNet(n_channels=1, n_classes=n_classes)
    else:
        raise ValueError("Invalid model name. Choose 'unet', 'deeplab', or 'attention_unet'.")
    net.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    logging.info(f"Model: {model_name} | Params: {total_params:,} total, {trainable_params:,} trainable")

    dataset = OilSpillDataset(dir_img, dir_mask, target_size=target_size, augment=True)
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val],
                                       generator=torch.Generator().manual_seed(42))
    loader_args = dict(batch_size=batch_size, num_workers=0, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)

    logging.info(f"Training: {n_train} samples, Validation: {n_val} samples, Classes: {n_classes}")

    optimizer = optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    # Loss function
    weights = torch.tensor([1.0] + [5.0] * (n_classes - 1), dtype=torch.float32).to(device)
    if loss_type == "combined":
        criterion = CombinedLoss(ce_weight=weights, dice_weight=0.5, ce_w=0.5)
    elif loss_type == "dice":
        criterion = DiceLoss()
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)

    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    best_iou = 0.0
    Path("saved_models/").mkdir(parents=True, exist_ok=True)
    Path("checkpoints/").mkdir(parents=True, exist_ok=True)

    # Training history for visualization
    history = {"model": model_name, "epochs": [], "params": total_params}

    for epoch in range(epochs):
        net.train()
        epoch_loss = 0
        epoch_start = time.time()

        with tqdm(total=n_train, desc=f"Epoch {epoch+1}/{epochs}", unit="img") as pbar:
            for images, targets in train_loader:
                images = images.to(device, dtype=torch.float32)
                targets = targets.to(device, dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    out = net(images)
                    logits = out["out"] if isinstance(out, (dict, OrderedDict)) else out
                    loss = criterion(logits, targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += loss.item()
                pbar.update(images.shape[0])
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        val_loss, ious = validate(net, val_loader, criterion, device, n_classes)
        mean_iou = ious['mean']
        scheduler.step(mean_iou)
        epoch_time = time.time() - epoch_start

        epoch_data = {
            "epoch": epoch + 1,
            "train_loss": round(epoch_loss / max(len(train_loader), 1), 4),
            "val_loss": round(val_loss, 4),
            "mean_iou": round(mean_iou, 4),
            "lr": optimizer.param_groups[0]['lr'],
            "time_s": round(epoch_time, 1),
        }
        history["epochs"].append(epoch_data)

        logging.info(f"Epoch {epoch+1}: TrainLoss={epoch_data['train_loss']:.4f}, "
                     f"ValLoss={val_loss:.4f}, IoU={mean_iou:.4f}, Time={epoch_time:.1f}s")

        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(net.state_dict(), "saved_models/best_model.pth")
            logging.info(f"  ★ New best model! IoU={best_iou:.4f}")
        if save_checkpoint:
            torch.save(net.state_dict(), f"checkpoints/{model_name}_epoch{epoch+1}.pth")

    history["best_iou"] = round(best_iou, 4)

    # Save training history
    history_path = f"saved_models/{model_name}_training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    logging.info(f"Training history saved to {history_path}")
    logging.info(f"Training complete! Best IoU: {best_iou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train segmentation model on oil spill dataset")
    parser.add_argument("--epochs", "-e", type=int, default=20)
    parser.add_argument("--batch-size", "-b", type=int, default=8)
    parser.add_argument("--learning-rate", "-l", type=float, default=1e-4)
    parser.add_argument("--model", "-m", type=str, default="unet",
                        choices=["unet", "deeplab", "attention_unet"])
    parser.add_argument("--n-classes", type=int, default=2)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--amp", action="store_true", default=False)
    parser.add_argument("--no-save", action="store_true", default=False)
    parser.add_argument("--loss", type=str, default="combined",
                        choices=["combined", "dice", "cross_entropy"])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_net(dir_img=Path("data/train_images"), dir_mask=Path("data/train_masks"),
              model_name=args.model, n_classes=args.n_classes, epochs=args.epochs,
              batch_size=args.batch_size, learning_rate=args.learning_rate,
              target_size=(args.size, args.size), amp=args.amp,
              save_checkpoint=not args.no_save, loss_type=args.loss)
