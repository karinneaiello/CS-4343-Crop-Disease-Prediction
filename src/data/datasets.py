# This file uses the csvs and loaders so the model can load the images in batches

from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from data.transforms import get_transforms

ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = ROOT / "data" / "manifests"

# read training csv and return the sorted list of unique classes for same mapping
def load_classes():
    df = pd.read_csv(MANIFESTS / "train.csv", header=None, names=["path", "label"])
    return sorted(df["label"].unique())

class ManifestDataset(Dataset):
    # read the csv and number each class name
    def __init__(self, split: str, transform, classes):
        df = pd.read_csv(MANIFESTS / f"{split}.csv", header=None, names=["path", "label"])
        idx = {c: i for i, c in enumerate(classes)}
        self.paths = [p.replace("\\", "/") for p in df["path"]]
        self.labels = [idx[l] for l in df["label"]]
        self.transform = transform

    def __len__(self):
        # num of images in the split
        return len(self.paths)

    def __getitem__(self, i):
        # return the transformed image and its label
        with Image.open(ROOT / self.paths[i]) as img:
            return self.transform(img.convert("RGB")), self.labels[i]

# If augment=True then training data is augmented and False means baseline, val/test are identical
def build_loaders(augment: bool, batch_size=32, num_workers=2):
    classes = load_classes()
    train = ManifestDataset("train", get_transforms(True, augment), classes)
    val = ManifestDataset("val", get_transforms(False, False), classes)
    test = ManifestDataset("test", get_transforms(False, False), classes)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        classes,
    )