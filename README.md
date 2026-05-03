# Dissertation — Data Augmentation & Model Capacity in Lightweight CNNs

## Project Structure

```
dissertation/
├── models.py         # Four CNN architectures (Tiny, Small, MobileNet-style, Baseline)
├── augmentation.py   # Augmentation pipeline (none / weak / moderate / strong)
├── train.py          # Training loop with metrics logging
├── experiment.py     # Full 4x4 grid runner
├── analyse.py        # Plotting and results tables
├── requirements.txt
├── data/             # Downloaded automatically by torchvision
└── results/
    ├── *.json        # Per-experiment results
    ├── *_summary.csv # Grid summary table
    └── plots/        # Generated figures
```

## Setup

```bash
pip install -r requirements.txt
```

## Running a Quick Test (single experiment)

```python
import torch
from models import get_model
from augmentation import get_transforms
from train import train
from torch.utils.data import DataLoader
import torchvision

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf, test_tf = get_transforms("moderate", "cifar10")
train_set = torchvision.datasets.CIFAR10("data", train=True,  download=True, transform=train_tf)
val_set   = torchvision.datasets.CIFAR10("data", train=False, download=True, transform=test_tf)

train_loader = DataLoader(train_set, batch_size=128, shuffle=True,  num_workers=2)
val_loader   = DataLoader(val_set,   batch_size=128, shuffle=False, num_workers=2)

model   = get_model("small", in_channels=3)
history = train(model, train_loader, val_loader, num_epochs=5, lr=1e-3,
                device=device, aug_level="moderate")
```

## Running the Full Experiment Grid

```bash
# Full CIFAR-10 grid (all 16 combinations, 30 epochs each)
python experiment.py --dataset cifar10 --epochs 30

# MNIST only
python experiment.py --dataset mnist --epochs 20

# Run specific models and augmentation levels only
python experiment.py --dataset cifar10 --models tiny small --aug-levels none strong --epochs 30
```

## Generating Plots

After experiments are complete:

```bash
python analyse.py --dataset cifar10
```

This produces:
- `results/plots/cifar10_convergence_curves.png`
- `results/plots/cifar10_test_acc_heatmap.png`
- `results/plots/cifar10_final_gen_gap_heatmap.png`
- `results/plots/cifar10_aug_sensitivity.png`

## Recommended Order

1. Run MNIST first (faster) to confirm everything works
2. Then run CIFAR-10 (this is your main dataset for the dissertation)
3. Run `analyse.py` to generate all plots
