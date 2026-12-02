
# Author: Diwen Chen

# This is a smoke test to ensure the pipeline works.

from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from models.toy_cnn import ToyCNN

# Constants
ROOT = Path(__file__).resolve().parents[1]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225] # mean and std from ImageNet
LIMIT_PER_CLASS = 10

class Smoke(Dataset):

    # Read the CSV files and take the first 10 rows of each class
    def __init__(self, csv: Path, classes: list[str]):
        df = pd.read_csv(csv, header=None, names=["path", "label"])
        df = df[df["label"].isin(classes)]
        df = df.groupby("label", group_keys=False).head(LIMIT_PER_CLASS)
        self.paths = df["path"].tolist()
        idx = {c: i for i, c in enumerate(classes)}
        self.labels = [idx[l] for l in df["label"]]
        self.t = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(ROOT / self.paths[i]) as img:
            return self.t(img.convert("RGB")), self.labels[i]


def main() -> None:

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Get the data set
    df = pd.read_csv(ROOT / "data/manifests/train.csv", header=None, names=["path", "label"])
    classes = sorted(df["label"].unique())
    print(f"classes={len(classes)} device={device}")
    ds = Smoke(ROOT / "data/manifests/train.csv", classes)
    print(f"subset={len(ds)} first_label={ds.labels[0]} first_path={ds.paths[0]}")
    x, y = ds[0]
    print(f"sample shape={tuple(x.shape)} dtype={x.dtype} min={x.min()} max={x.max()}")

    # Get torch components
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)
    model = ToyCNN(len(classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    # Train for a bit
    for step, (xb, yb) in enumerate(loader):
        if step == 5:
            break
        xb, yb = xb.to(device), yb.to(device)
        loss = criterion(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"step={step} xb={tuple(xb.shape)} yb={tuple(yb.shape)} loss={loss.item()}")

    print("Finished Training.")

if __name__ == "__main__":
    main()