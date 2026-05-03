"""
train.py
Training and evaluation loops for the dissertation experiments.
Logs: accuracy, loss, generalisation gap, inference time, and convergence curves.
"""

import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from augmentation import apply_batch_augmentation, mixup_criterion


# ---------------------------------------------------------------------------
# Single epoch — train
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, aug_level):
    """
    Runs one training epoch.

    Returns:
        avg_loss (float), accuracy (float 0-1)
    """
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        # Batch-level augmentation (MixUp / CutMix for 'strong')
        x, y_a, y_b, lam, mix_type = apply_batch_augmentation(x, y, aug_level)

        optimizer.zero_grad()
        logits = model(x)

        if mix_type is not None:
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        # Accuracy: use the dominant label for mixed batches
        preds = logits.argmax(dim=1)
        if mix_type is not None:
            correct += (lam * (preds == y_a).float() +
                        (1 - lam) * (preds == y_b).float()).sum().item()
        else:
            correct += (preds == y).sum().item()
        total += x.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Single epoch — evaluate
# ---------------------------------------------------------------------------

def evaluate(model, loader, criterion, device):
    """
    Evaluates model on a DataLoader.

    Returns:
        avg_loss (float), accuracy (float 0-1)
    """
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y)

            total_loss += loss.item() * x.size(0)
            correct    += (logits.argmax(dim=1) == y).sum().item()
            total      += x.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Measure inference time
# ---------------------------------------------------------------------------

def measure_inference_time(model, loader, device, n_batches=50):
    """
    Measures average per-sample inference time in milliseconds.

    Args:
        n_batches: Number of batches to average over (keep this small)

    Returns:
        ms_per_sample (float)
    """
    model.eval()
    times = []

    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= n_batches:
                break
            x = x.to(device)
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            times.append((t1 - t0) / x.size(0))

    return float(1000 * sum(times) / len(times))  # convert to ms


# ---------------------------------------------------------------------------
# Full training run
# ---------------------------------------------------------------------------

def train(
    model,
    train_loader,
    val_loader,
    num_epochs: int,
    lr: float,
    device: torch.device,
    aug_level: str,
    scheduler_type: str = "cosine",
    verbose: bool = True,
):
    """
    Full training run with logging.

    Args:
        model:          nn.Module — the CNN to train
        train_loader:   DataLoader for training data
        val_loader:     DataLoader for validation/test data
        num_epochs:     Number of training epochs
        lr:             Initial learning rate
        device:         torch.device
        aug_level:      One of 'none', 'weak', 'moderate', 'strong'
        scheduler_type: 'cosine' or 'step'
        verbose:        Print per-epoch progress

    Returns:
        history (dict) with keys:
            train_loss, train_acc, val_loss, val_acc, gen_gap
    """
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=num_epochs // 3, gamma=0.1)

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
        "gen_gap":    [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, aug_level
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        gen_gap = train_acc - val_acc

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["gen_gap"].append(gen_gap)

        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(
                f"  Epoch {epoch:3d}/{num_epochs} | "
                f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}  "
                f"gen_gap={gen_gap:+.4f}  lr={scheduler.get_last_lr()[0]:.5f}"
            )

    return history
