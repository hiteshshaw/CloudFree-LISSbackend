"""
train.py
--------
Stage 3: train the cloud-removal U-Net.

Strategy: self-supervised synthetic-cloud training.
    1. Take cloud-free image patches (data_preprocessing.py output).
    2. On the fly, synthesize a realistic cloud occlusion (dataset.py).
    3. Feed [cloudy_image, cloud_mask] into the U-Net.
    4. Train it to reconstruct the original cloud-free patch using a
       combined L1 + SSIM + Edge-Aware loss (losses.py).

Enhanced version features:
    - Linear learning rate warmup (first WARMUP_EPOCHS epochs)
    - Gradient clipping to prevent gradient explosion
    - Early stopping (patience-based) to avoid overfitting
    - Automatic Mixed Precision (AMP) for faster GPU training
    - Validation logging with PSNR tracking
    - Reseeding dataset per epoch for maximum cloud pattern diversity
"""

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import autocast, GradScaler

from app.config import (
    PATCH_DIR, CHECKPOINT_PATH, CHECKPOINT_DIR,
    DEVICE, LEARNING_RATE, BATCH_SIZE, NUM_EPOCHS, WARMUP_EPOCHS,
    EARLY_STOPPING_PATIENCE, GRADIENT_CLIP_NORM, RANDOM_SEED,
)
from app.dataset import CloudRemovalDataset
from app.model import build_model, count_parameters
from app.losses import CloudRemovalLoss
from app.metrics import compute_psnr


def get_dataloaders(batch_size: int, val_split: float = 0.1):
    # Enable augmentations for training
    dataset = CloudRemovalDataset(patch_dir=PATCH_DIR, augment=True)

    val_size = max(1, int(len(dataset) * val_split)) if len(dataset) > 1 else 0
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    if val_size > 0:
        train_set, val_set = random_split(dataset, [train_size, val_size], generator=generator)
        # Turn off augmentation on validation set for stable validation evaluation
        # (Though we still generate random synthetic clouds on it for testing reconstruction)
        val_set.dataset.augment = None
    else:
        train_set, val_set = dataset, None

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0) if val_set else None

    return train_loader, val_loader


def run_epoch(model, loader, criterion, optimizer=None, scaler=None, device="cpu") -> dict:
    """One pass over `loader`. If `optimizer` is given, trains; otherwise evaluates."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    totals = {"loss": 0.0, "l1": 0.0, "ssim_loss": 0.0, "psnr": 0.0}
    n_batches = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for model_input, target, mask in loader:
            model_input = model_input.to(device)
            target = target.to(device)
            mask = mask.to(device)

            # Mixed precision training
            use_amp = (device == "cuda" and is_train)
            with autocast(enabled=use_amp):
                pred = model(model_input)
                losses = criterion(pred, target, cloud_mask=mask)

            if is_train:
                optimizer.zero_grad()
                if scaler is not None:
                    scaler.scale(losses["loss"]).backward()
                    # Unscale gradients before clipping
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    losses["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                    optimizer.step()

            # Calculate PSNR for tracking
            with torch.no_grad():
                pred_np = pred.detach().cpu().numpy().transpose(0, 2, 3, 1)
                target_np = target.cpu().numpy().transpose(0, 2, 3, 1)
                batch_psnr = sum(compute_psnr(p, t) for p, t in zip(pred_np, target_np)) / len(pred_np)

            for k in ["loss", "l1", "ssim_loss"]:
                totals[k] += float(losses[k].detach())
            totals["psnr"] += batch_psnr
            n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def get_lr_multiplier(epoch: int, warmup_epochs: int = WARMUP_EPOCHS) -> float:
    """Calculates linear warmup multiplier."""
    if epoch <= warmup_epochs:
        return float(epoch) / float(warmup_epochs)
    return 1.0


def train(
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    device: str = DEVICE,
    checkpoint_path: str = CHECKPOINT_PATH,
) -> None:
    device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
    print(f"[train] Using device: {device}")

    train_loader, val_loader = get_dataloaders(batch_size)
    print(f"[train] Train batches: {len(train_loader)}"
          + (f" | Val batches: {len(val_loader)}" if val_loader else " | No val split (dataset too small)"))

    model = build_model(device)
    print(f"[train] Model parameters: {count_parameters(model):,}")

    criterion = CloudRemovalLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # Cosine annealing scheduler
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - WARMUP_EPOCHS, eta_min=1e-6
    )

    scaler = GradScaler() if device == "cuda" else None

    best_val_loss = float("inf")
    best_val_psnr = 0.0
    epochs_no_improve = 0
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        # Reseed dataset generators for epoch-level diversity
        if hasattr(train_loader.dataset, "reseed"):
            train_loader.dataset.reseed(epoch)
        if val_loader is not None and hasattr(val_loader.dataset, "reseed"):
            val_loader.dataset.reseed(epoch)

        # Learning rate scheduling with Warmup
        if epoch <= WARMUP_EPOCHS:
            current_lr = lr * get_lr_multiplier(epoch)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
        else:
            cosine_scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']

        train_metrics = run_epoch(model, train_loader, criterion, optimizer, scaler, device)

        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, criterion, optimizer=None, scaler=None, device=device)
        else:
            val_metrics = train_metrics

        elapsed = time.time() - t0

        print(
            f"[train] Epoch {epoch:03d}/{epochs} | LR={current_lr:.6f} | "
            f"train_loss={train_metrics['loss']:.4f} (l1={train_metrics['l1']:.4f}, ssim_loss={train_metrics['ssim_loss']:.4f}) | "
            f"val_loss={val_metrics['loss']:.4f} (val_psnr={val_metrics['psnr']:.2f}dB) | {elapsed:.1f}s"
        )

        # Early Stopping check and checkpointing
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_val_psnr = val_metrics["psnr"]
            epochs_no_improve = 0
            
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": best_val_loss,
                "val_psnr": best_val_psnr,
            }, checkpoint_path)
            print(f"[train] Saved new best checkpoint (val_loss={best_val_loss:.4f}, val_psnr={best_val_psnr:.2f}dB) -> {checkpoint_path}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                print(f"[train] Early stopping triggered after {epoch} epochs of no improvement.")
                break

    print(f"[train] Training complete. Best val_loss={best_val_loss:.4f} (PSNR={best_val_psnr:.2f}dB). Checkpoint at {checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MeghMukt AI cloud-removal U-Net.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--device", type=str, default=DEVICE)
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, device=args.device)
