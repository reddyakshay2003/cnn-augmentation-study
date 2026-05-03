"""
augmentation.py
Configurable data augmentation pipeline with four strength levels:
    none, weak, moderate, strong

Also includes MixUp and CutMix implementations compatible with PyTorch DataLoader.
"""

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------------
# Standard transforms per augmentation level
# ---------------------------------------------------------------------------

def get_transforms(level: str, dataset: str = "cifar10"):
    """
    Returns a (train_transform, test_transform) tuple.

    Args:
        level:   One of 'none', 'weak', 'moderate', 'strong'
        dataset: 'mnist' or 'cifar10'  — controls image size and normalisation

    Returns:
        train_transform, test_transform
    """
    level = level.lower()
    if level not in ("none", "weak", "moderate", "strong"):
        raise ValueError(f"Unknown augmentation level '{level}'")
    if dataset not in ("mnist", "cifar10"):
        raise ValueError(f"Unknown dataset '{dataset}'")

    # --- Normalisation stats ---
    if dataset == "mnist":
        mean, std = (0.1307,), (0.3081,)
        image_size = 28
        to_tensor = [T.ToTensor(), T.Normalize(mean, std)]
    else:  # cifar10
        mean = (0.4914, 0.4822, 0.4465)
        std  = (0.2470, 0.2435, 0.2616)
        image_size = 32
        to_tensor = [T.ToTensor(), T.Normalize(mean, std)]

    # --- Test transform (always the same: resize + normalise) ---
    test_transform = T.Compose(to_tensor)

    # --- Train transforms by level ---
    if level == "none":
        train_transform = T.Compose(to_tensor)

    elif level == "weak":
        train_transform = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            *to_tensor,
        ])

    elif level == "moderate":
        pad = max(4, image_size // 8)
        train_transform = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=20, translate=(0.1, 0.1), shear=10),
            T.RandomCrop(image_size, padding=pad),
            T.ColorJitter(brightness=0.2, contrast=0.2) if dataset == "cifar10" else T.Grayscale(1),
            *to_tensor,
            T.RandomErasing(p=0.3, scale=(0.02, 0.1)),   # light random erasing
        ])

    else:  # strong
        # MixUp and CutMix are applied in the training loop (see mixup_cutmix_fn below)
        # Here we apply strong spatial / colour transforms as the base pipeline
        pad = max(4, image_size // 8)
        train_transform = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomAffine(degrees=30, translate=(0.15, 0.15), shear=15),
            T.RandomCrop(image_size, padding=pad),
          T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1) if dataset == "cifar10" else T.Grayscale(1),
            *to_tensor,
            T.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        ])

    return train_transform, test_transform


# ---------------------------------------------------------------------------
# MixUp
# ---------------------------------------------------------------------------

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """
    Applies MixUp to a batch.

    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Loss for MixUp: weighted combination of two label losses."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ---------------------------------------------------------------------------
# CutMix
# ---------------------------------------------------------------------------

def cutmix_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 1.0):
    """
    Applies CutMix to a batch.

    Returns:
        mixed_x, y_a, y_b, lam
    """
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0

    batch_size, _, H, W = x.size()
    index = torch.randperm(batch_size, device=x.device)

    # Cut region proportional to 1 - lam
    cut_ratio = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_ratio)
    cut_w = int(W * cut_ratio)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]

    # Recompute lam based on actual cut area
    lam = 1 - (x2 - x1) * (y2 - y1) / (W * H)
    return mixed_x, y, y[index], lam


# ---------------------------------------------------------------------------
# Combined MixUp / CutMix helper for the training loop
# ---------------------------------------------------------------------------

def apply_batch_augmentation(x: torch.Tensor, y: torch.Tensor, level: str):
    """
    For 'strong' level: randomly applies either MixUp or CutMix.
    For other levels: returns (x, y, None, None, None) — no batch mixing needed.

    Usage in training loop:
        x, y_a, y_b, lam, mix_type = apply_batch_augmentation(x, y, level)
        pred = model(x)
        if mix_type is not None:
            loss = mixup_criterion(criterion, pred, y_a, y_b, lam)
        else:
            loss = criterion(pred, y)
    """
    if level != "strong":
        return x, y, None, 1.0, None

    use_cutmix = np.random.random() < 0.5
    if use_cutmix:
        mixed_x, y_a, y_b, lam = cutmix_data(x, y, alpha=1.0)
        return mixed_x, y_a, y_b, lam, "cutmix"
    else:
        mixed_x, y_a, y_b, lam = mixup_data(x, y, alpha=0.4)
        return mixed_x, y_a, y_b, lam, "mixup"


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    levels = ["none", "weak", "moderate", "strong"]
    datasets = ["mnist", "cifar10"]

    for ds in datasets:
        print(f"\n{ds.upper()}")
        for lvl in levels:
            train_tf, test_tf = get_transforms(lvl, ds)
            print(f"  {lvl:<10} train steps: {len(train_tf.transforms)}")
