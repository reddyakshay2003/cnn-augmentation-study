"""
analyse.py
Generates all plots and tables needed for the dissertation results chapter.

Usage:
    python analyse.py --dataset cifar10

Outputs (saved to results/plots/):
    - convergence_curves.png    — val accuracy over epochs for all 16 runs
    - accuracy_heatmap.png      — test accuracy grid (model x aug level)
    - gen_gap_heatmap.png       — generalisation gap grid
    - aug_sensitivity.png       — accuracy vs aug level per model
"""

import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

RESULTS_DIR = Path("results")
PLOTS_DIR   = RESULTS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = ["tiny", "small", "mobilenet", "baseline"]
AUG_LEVELS = ["none", "weak", "moderate", "strong"]

MODEL_LABELS = {
    "tiny":      "Tiny CNN",
    "small":     "Small CNN",
    "mobilenet": "MobileNet-style",
    "baseline":  "Baseline CNN",
}

AUG_LABELS = {
    "none":     "No Aug",
    "weak":     "Weak",
    "moderate": "Moderate",
    "strong":   "Strong",
}

COLORS = ["#4f86c6", "#e07b39", "#5aaa6e", "#b25bb2"]


# ---------------------------------------------------------------------------
# Load all results for a given dataset
# ---------------------------------------------------------------------------

def load_results(dataset):
    results = {}
    for model in ALL_MODELS:
        results[model] = {}
        for aug in AUG_LEVELS:
            fpath = RESULTS_DIR / f"{dataset}_{model}_{aug}.json"
            if fpath.exists():
                with open(fpath) as f:
                    results[model][aug] = json.load(f)
            else:
                results[model][aug] = None
    return results


# ---------------------------------------------------------------------------
# 1. Convergence curves
# ---------------------------------------------------------------------------

def plot_convergence(results, dataset):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    axes = axes.flatten()

    for i, model in enumerate(ALL_MODELS):
        ax = axes[i]
        for j, aug in enumerate(AUG_LEVELS):
            r = results[model][aug]
            if r is None:
                continue
            val_acc = [v * 100 for v in r["history"]["val_acc"]]
            ax.plot(val_acc, label=AUG_LABELS[aug], color=COLORS[j], linewidth=1.8)

        ax.set_title(MODEL_LABELS[model], fontsize=12, fontweight="bold")
        ax.set_ylabel("Validation accuracy (%)")
        ax.set_xlabel("Epoch")
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter("%.1f"))
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Convergence curves — {dataset.upper()}", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = PLOTS_DIR / f"{dataset}_convergence_curves.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# 2. Accuracy heatmap (test accuracy)
# ---------------------------------------------------------------------------

def plot_heatmap(results, dataset, metric="test_acc", title_suffix="Test accuracy"):
    data = np.full((len(ALL_MODELS), len(AUG_LEVELS)), np.nan)

    for i, model in enumerate(ALL_MODELS):
        for j, aug in enumerate(AUG_LEVELS):
            r = results[model][aug]
            if r is not None:
                data[i, j] = r[metric] * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, cmap="YlGn", aspect="auto", vmin=np.nanmin(data), vmax=np.nanmax(data))

    ax.set_xticks(range(len(AUG_LEVELS)))
    ax.set_xticklabels([AUG_LABELS[a] for a in AUG_LEVELS])
    ax.set_yticks(range(len(ALL_MODELS)))
    ax.set_yticklabels([MODEL_LABELS[m] for m in ALL_MODELS])

    for i in range(len(ALL_MODELS)):
        for j in range(len(AUG_LEVELS)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.1f}%", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if data[i, j] < (np.nanmin(data) + np.nanmax(data)) / 2 else "black")

    plt.colorbar(im, ax=ax, label=f"{title_suffix} (%)")
    ax.set_title(f"{title_suffix} — {dataset.upper()}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Augmentation level")
    ax.set_ylabel("Model")

    plt.tight_layout()
    safe_metric = metric.replace("_", "-")
    out = PLOTS_DIR / f"{dataset}_{safe_metric}_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# 3. Augmentation sensitivity — line chart per model
# ---------------------------------------------------------------------------

def plot_aug_sensitivity(results, dataset):
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(AUG_LEVELS))

    for i, model in enumerate(ALL_MODELS):
        accs = []
        for aug in AUG_LEVELS:
            r = results[model][aug]
            accs.append(r["test_acc"] * 100 if r is not None else np.nan)

        ax.plot(x, accs, marker="o", label=MODEL_LABELS[model],
                color=COLORS[i], linewidth=2, markersize=7)

    ax.set_xticks(list(x))
    ax.set_xticklabels([AUG_LABELS[a] for a in AUG_LEVELS])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xlabel("Augmentation level")
    ax.set_title(f"Augmentation sensitivity by model capacity — {dataset.upper()}",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    out = PLOTS_DIR / f"{dataset}_aug_sensitivity.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ---------------------------------------------------------------------------
# 4. Print a summary table to terminal
# ---------------------------------------------------------------------------

def print_summary_table(results, dataset):
    header = f"{'Model':<18}" + "".join(f"{AUG_LABELS[a]:>12}" for a in AUG_LEVELS)
    print(f"\n{dataset.upper()} — Test accuracy (%)")
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for model in ALL_MODELS:
        row = f"{MODEL_LABELS[model]:<18}"
        for aug in AUG_LEVELS:
            r = results[model][aug]
            row += f"{r['test_acc']*100:>11.2f}%" if r else f"{'N/A':>12}"
        print(row)
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10"])
    args = parser.parse_args()

    results = load_results(args.dataset)

    plot_convergence(results, args.dataset)
    plot_heatmap(results, args.dataset, "test_acc",      "Test accuracy")
    plot_heatmap(results, args.dataset, "final_gen_gap", "Generalisation gap")
    plot_aug_sensitivity(results, args.dataset)
    print_summary_table(results, args.dataset)

    print("Analysis complete. Plots saved to results/plots/")
