
# This file is to train the models.

from __future__ import annotations
import argparse
import json
import subprocess
import time
from pathlib import Path

from torch.nn.modules import loss
from tqdm import tqdm
import random
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from models.resnet18 import resnet18
from models.toy_cnn import ToyCNN
from data.transforms import get_transforms

ROOT = Path(__file__).resolve().parents[1]


# Defines what attributes we can tweak with command lines
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["resnet18", "toy"], default="resnet18", help="Model Architecture")
    ap.add_argument("--scratch", action="store_true", help="Random Init, no ImageNet pretrained weights")
    ap.add_argument("--epochs", type=int, default=20, help="Number of epochs")
    ap.add_argument("--batch_size", type=int, default=128, help="Batch Size")
    ap.add_argument("--lr", type=float, default=0.0001, help="Learning Rate")
    ap.add_argument("--weight_decay", type=float, default=0.0001, help="Weight Decay")
    ap.add_argument("--limit", type=int, default=None, help="Limit the number of images taken from per class")
    ap.add_argument("--workers", type=int, default=4, help="Number of workers")
    ap.add_argument("--seed", type=int, default=42, help="Seed")
    ap.add_argument("--out", default=None, help="Output folder location, defaults to runs/<timestamp>_<arch>")
    ap.add_argument("--tag", default="", help="Tag for this run")
    ap.add_argument("--patience", type=int, default=5, help="Patience for early stopping")
    ap.add_argument("--aug", default=True, help="Augmentation On/off")
    return ap.parse_args()


# Make the dataset
# Very similar to Smoke class in smoke.py
class LeafDataset(Dataset):

    def __init__(self, csv: Path, aug: bool, classes: list[str], train: bool, limit: int | None = None):
        df = pd.read_csv(csv, header=None, names=["path", "label"])
        df = df[df["label"].isin(classes)]
        if limit:
            df = df.groupby("label", group_keys=False).head(limit)
        self.paths = df["path"].tolist()
        idx = {c: i for i, c in enumerate(classes)}
        self.labels = [idx[l] for l in df["label"]]
        self.t = get_transforms(train, aug)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(ROOT / self.paths[i]) as img:
            return self.t(img.convert("RGB")), self.labels[i]


# Count how many images each class has
# Returns a length-22 tensor indexed by class id
def class_counts(ds: LeafDataset, n_classes: int) -> torch.Tensor:
    counts = torch.zeros(n_classes, dtype=torch.long)
    for label in ds.labels:
        counts[label] += 1
    return counts


# Make the Loader
def make_loader(ds: LeafDataset, args: argparse.Namespace, n_classes: int, train: bool) -> DataLoader:

    # Train loader with class balanced sampling
    if train:
        # Get the number of images each class has
        counts = class_counts(ds, n_classes)

        # Balance the weight of every class; large classes get smaller weights, small classes get bigger weights
        per_class = (1.0 / counts.clamp(min=1).float())

        # Give every image its class weight
        sample_weights = per_class[torch.tensor(ds.labels)]

        # Construct the sampler so that images from rare classes get sampled more often
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(ds), replacement=True)

        return DataLoader(
            ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.workers, pin_memory=True, drop_last=True
        )

    # Val loader
    return DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True
    )


# Train one epoch
# Returns a tuple of mean loss, ground truth class ids, predicted class ids
# Mean loss is the average cross entropy loss per image
def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    crit: nn.Module,
    device: str,
) -> tuple[float, list[int], list[int]]:

    model.train()
    total_loss, preds, golds = 0.0, [], []

    for x, y in tqdm(loader, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = crit(logits, y)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        total_loss += loss.item() * x.size(0)
        preds += logits.argmax(1).detach().cpu().tolist()
        golds += y.detach().cpu().tolist()

    return total_loss / len(loader.dataset), golds, preds


# Eval one epoch
@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    crit: nn.Module,
    device: str,
) -> tuple[float, list[int], list[int]]:

    model.eval()
    total_loss, preds, golds = 0.0, [], []

    for x, y in tqdm(loader, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = crit(logits, y)

        total_loss += loss.item() * x.size(0)
        preds += logits.argmax(1).detach().cpu().tolist()
        golds += y.detach().cpu().tolist()

    return total_loss / len(loader.dataset), golds, preds


# Return metrics numbers
def metrics(golds: list[int], preds: list[int], n_classes: int) -> dict:
    return {
        "acc": accuracy_score(golds, preds),
        "macro_f1": f1_score(golds, preds, average="macro", zero_division=0),
        "cm": confusion_matrix(golds, preds, labels=range(n_classes)),
    }


# Main function that runs the training
def main() -> None:
    args = parse_args()

    # set seed
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # set device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get train csv
    tr_df = pd.read_csv(ROOT / "data/manifests/train.csv", header=None, names=["path", "label"])
    classes = sorted(tr_df["label"].unique().tolist())
    n_classes = len(classes)

    # Prepare the output file for the run
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / (args.out or f"runs/{stamp}_{args.arch}")
    out.mkdir(parents=True, exist_ok=True)
    meta = {"args": vars(args), "device": device, "classes": classes}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # Get datasets and loaders
    train_ds = LeafDataset(ROOT / "data/manifests/train.csv", args.aug, classes, True, args.limit)
    val_ds = LeafDataset(ROOT / "data/manifests/val.csv", False, classes, False, args.limit)
    train_loader = make_loader(train_ds, args, n_classes, True)
    val_loader = make_loader(val_ds, args, n_classes, False)

    # Get the model
    if args.arch == "toy":
        model = ToyCNN(n_classes).to(device)
    elif args.arch == "resnet18":
        model = resnet18(n_classes, pretrained=not args.scratch).to(device)
    else:
        model = resnet18(n_classes, pretrained=not args.scratch).to(device)

    # Loss function (cross entropy)
    crit = nn.CrossEntropyLoss()

    # optimizer (Adam)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # learning rate scheduler (Cosine)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Training loop
    best, bad, epoch = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):

        # Train and evaluate
        tr_loss, _, _ = train_epoch(model, train_loader, opt, crit, device)
        val_loss, golds, preds = eval_epoch(model, val_loader, crit, device)
        m = metrics(golds, preds, n_classes)

        # Step lr scheduler
        sched.step()

        # Print metrics
        print(f"ep {epoch} tr_loss: {tr_loss} val_loss: {val_loss} "
              f"acc {m['acc']:.3f} macro_f1 {m['macro_f1']:.3f}")

        # Early stopping
        if m["macro_f1"] > best:
            best, bad = m["macro_f1"], 0
            # Store the best model
            torch.save({"model": model.state_dict(), "classes": classes}, out / "best.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    # Test with the best model
    model.load_state_dict(torch.load(out / f"best.pt")["model"])
    test_ds = LeafDataset(ROOT / "data/manifests/test.csv", False, classes, False)
    test_loader = make_loader(test_ds, args, n_classes, False)
    _, golds, preds = eval_epoch(model, test_loader, crit, device)
    m = metrics(golds, preds, n_classes)
    torch.save(m["cm"], out / "test_cm.pt")
    print(f"test acc {m['acc']:.3f} macro_f1 {m['macro_f1']:.3f}")

    # Write the run to the results file
    row = {
        "ts": stamp, "tag": args.tag, "arch": args.arch,
        "scratch": args.scratch, "seed": args.seed, "epochs": epoch,
        "lr": args.lr, "batch": args.batch_size,
        "best_val_f1": best, "test_acc": m["acc"], "test_f1": m["macro_f1"],
    }
    path = ROOT / "results.csv"
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    main()
