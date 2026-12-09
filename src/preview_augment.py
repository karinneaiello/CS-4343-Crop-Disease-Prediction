# This file makes a picture to be able to see what the augmentations look like

from pathlib import Path
import torch
from torchvision.utils import make_grid, save_image
from data.transforms import get_transforms, MEAN, STD
from train import LeafDataset
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    torch.manual_seed(0)
    tr_df = pd.read_csv(ROOT / "data/manifests/train.csv", header=None, names=["path", "label"])
    classes = sorted(tr_df["label"].unique())
    plain = LeafDataset(ROOT / "data/manifests/train.csv", False, classes, True)
    aug = LeafDataset(ROOT / "data/manifests/train.csv", True, classes, True)
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    rows = []

    # pick 5 different images and show the og and 3 random augmentations of each
    for i in (0, 500, 3000, 9000, 15000):
        rows.append(plain[i][0])
        rows += [aug[i][0] for _ in range(3)]
    imgs = torch.stack([(r * std + mean).clamp(0, 1) for r in rows])
    out = ROOT / "augment_preview.png"
    save_image(make_grid(imgs, nrow=4), out)
    print(f"saved {out}")

if __name__ == "__main__":
    main()