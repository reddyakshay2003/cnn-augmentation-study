"""
experiment.py
Runs the full 4 (models) x 4 (augmentation levels) experimental grid.
Results are saved to results/ as JSON and a summary CSV.

Usage:
    python experiment.py --dataset cifar10 --epochs 30
    python experiment.py --dataset mnist   --epochs 20 --models tiny small
"""

import argparse
import json
import csv
import os
import time
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, random_split

from models import get_model, count_params
from augmentation import get_transforms
from train import train, evaluate, measure_inference_time


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ALL_MODELS  = ["tiny", "small", "mobilenet", "baseline"]
AUG_LEVELS  = ["none", "weak", "moderate", "strong"]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_dataset(dataset: str, aug_level: str, batch_size: int, val_split: float = 0.1):
    """
    Downloads and prepares MNIST or CIFAR-10 with the requested augmentation.

    Returns:
        train_loader, val_loader, test_loader, in_channels
    """
    train_tf, test_tf = get_transforms(aug_level, dataset)

    if dataset == "mnist":
        in_channels = 1
        train_full = torchvision.datasets.MNIST(root="data", train=True,  download=True, transform=train_tf)
        test_set   = torchvision.datasets.MNIST(root="data", train=False, download=True, transform=test_tf)
    else:  # cifar10
        in_channels = 3
        train_full = torchvision.datasets.CIFAR10(root="data", train=True,  download=True, transform=train_tf)
        test_set   = torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=test_tf)

    # Carve out a validation split from training data
    val_size   = int(len(train_full) * val_split)
    train_size = len(train_full) - val_size
    train_set, val_set = random_split(
        train_full, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Val/test use test transforms — wrap with the correct transform
    if dataset == "mnist":
        val_base = torchvision.datasets.MNIST(root="data", train=True, download=True, transform=test_tf)
    else:
        val_base = torchvision.datasets.CIFAR10(root="data", train=True, download=True, transform=test_tf)

    val_set_clean = torch.utils.data.Subset(val_base, val_set.indices)

    train_loader = DataLoader(train_set,      batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_set_clean,  batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_set,       batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader, in_channels


# ---------------------------------------------------------------------------
# Single experiment
# ---------------------------------------------------------------------------

def run_experiment(model_name, aug_level, dataset, epochs, lr, batch_size, device):
    """
    Trains one (model, augmentation) combination and returns a result dict.
    """
    print(f"\n{'='*60}")
    print(f"  Model: {model_name}  |  Aug: {aug_level}  |  Dataset: {dataset}")
    print(f"{'='*60}")

    train_loader, val_loader, test_loader, in_channels = load_dataset(
        dataset, aug_level, batch_size
    )

    model = get_model(model_name, in_channels=in_channels)
    param_count = count_params(model)
    print(f"  Parameters: {param_count:,}")

    t_start = time.time()
    history = train(
        model, train_loader, val_loader,
        num_epochs=epochs, lr=lr,
        device=device, aug_level=aug_level,
        verbose=True,
    )
    train_time = time.time() - t_start

    # Final test accuracy
    import torch.nn as nn
    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    inference_ms = measure_inference_time(model, test_loader, device)

    result = {
        "model":         model_name,
        "aug_level":     aug_level,
        "dataset":       dataset,
        "parameters":    param_count,
        "test_acc":      round(test_acc, 5),
        "test_loss":     round(test_loss, 5),
        "final_val_acc": round(history["val_acc"][-1], 5),
        "final_gen_gap": round(history["gen_gap"][-1], 5),
        "best_val_acc":  round(max(history["val_acc"]), 5),
        "inference_ms":  round(inference_ms, 4),
        "train_time_s":  round(train_time, 1),
        "history":       history,
    }

    # Save per-experiment JSON
    fname = RESULTS_DIR / f"{dataset}_{model_name}_{aug_level}.json"
    with open(fname, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved → {fname}")

    return result


# ---------------------------------------------------------------------------
# Main grid runner
# ---------------------------------------------------------------------------

def run_grid(dataset, epochs, lr, batch_size, device, models_to_run, aug_levels_to_run):
    all_results = []

    for model_name in models_to_run:
        for aug_level in aug_levels_to_run:
            result = run_experiment(
                model_name, aug_level, dataset, epochs, lr, batch_size, device
            )
            all_results.append(result)

    # Write summary CSV (excludes history to keep it readable)
    csv_path = RESULTS_DIR / f"{dataset}_summary.csv"
    fieldnames = [k for k in all_results[0].keys() if k != "history"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: v for k, v in r.items() if k != "history"})

    print(f"\nGrid complete. Summary → {csv_path}")
    return all_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dissertation experiment grid runner")

    parser.add_argument("--dataset",    default="cifar10", choices=["mnist", "cifar10"])
    parser.add_argument("--epochs",     type=int, default=30)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--models",     nargs="+", default=ALL_MODELS,
                        choices=ALL_MODELS, help="Which models to run")
    parser.add_argument("--aug-levels", nargs="+", default=AUG_LEVELS,
                        choices=AUG_LEVELS, help="Which augmentation levels to run")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_grid(
        dataset=args.dataset,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        device=device,
        models_to_run=args.models,
        aug_levels_to_run=args.aug_levels,
    )
