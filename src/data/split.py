
# Author: Diwen Chen

# This file splits the images into train, val, and test sets.
# 70% train, 15% val, 15% test

from __future__ import annotations
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
from sklearn.model_selection import train_test_split

# Constants
SEED = 42
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "manifests"
EXTS = {".jpg", ".jpeg", ".png"}
EXPECTED_CLASSES = 22

# Map each class to the list of images belonging to it
def collect() -> dict[str, list[str]]:
    by_label: dict[str, list[str]] = defaultdict(list)
    for p in sorted(RAW.rglob("*")):
        # Skip non-image files
        if p.suffix.lower() not in EXTS:
            continue

        # Get the path after raw
        rel = p.relative_to(RAW)

        # Skip stray files
        if len(rel.parts) < 3:
            continue

        # Use the label "[crop name] / [class name]"
        label = f"{rel.parts[-3]}/{rel.parts[-2]}"

        # Store the path relative to repo root
        by_label[label].append(str(p.relative_to(ROOT)))

    return dict(sorted(by_label.items()))


def main() -> int:

    # Get a map of each class to its list of images
    data = collect()
    print(f"{len(data)} classes, {sum(map(len, data.values()))} images")
    if len(data) != EXPECTED_CLASSES:
        print(f"ERROR: expected {EXPECTED_CLASSES} classes, got {len(data)} instead.", file=sys.stderr)
        return -1

    # Split the images into train, validation, and test
    train, val, test = [], [], []
    for label, paths in data.items():
        if len(paths) < 10:
            print(f"WARNING: {label} class only has {len(paths)} images. Too few to split meaningfully", file=sys.stderr)
        tr, rest = train_test_split(paths, test_size=0.30, random_state=SEED)
        va, te = train_test_split(rest, test_size=0.50, random_state=SEED)
        train += [(p, label) for p in tr]
        val += [(p, label) for p in va]
        test += [(p, label) for p in te]

    # Write three csv for train, val, and test
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val), ("test", test)):
        rows.sort()
        with open(OUT / f"{name}.csv", "w", newline="") as file:
            csv.writer(file).writerows(rows)

    # Check no image appear in more than one split
    # Also check there are every class in the train set
    sets = {n: {p for p, _ in rows} for n, rows in
            (("train", train), ("val", val), ("test", test))}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]
    assert {l for _, l in train} == set(data)

    # Hash the three csv files
    # Used to confirm people has the same split
    with open(OUT / "SHA256SUMS", "w") as file:
        for name in ("train", "val", "test"):
            h = hashlib.sha256((OUT / f"{name}.csv").read_bytes()).hexdigest()
            file.write(f"{h} {name}.csv\n")

    # print the split result
    print(f"train={len(train)}, val={len(val)}, test={len(test)}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())