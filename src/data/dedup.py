
# Author: Diwen Chen

# dedup.py finds and removes nearly identical images in the data.
# This is to prevent exposing the same image to train set and val set.

from __future__ import annotations
import csv
import shutil
from collections import defaultdict
from pathlib import Path
import imagehash
from PIL import Image

# Define the working directory
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DUPES = ROOT / "data" / "dupes"
REPORT = ROOT / "data" / "dedup_report.csv"

EXTS = {".jpg", ".jpeg", ".png"}
THRESHOLD = 5

# Splits the hash into 8 bytes and return them as a list
def bands(h: int) -> list[int]:
    return [(h >> (8 * i)) & 0xFF for i in range(8)]

def main() -> None:

    # Get a sorted list of every image path in data/raw
    files = sorted(p for p in RAW.rglob("*") if p.suffix.lower() in EXTS)
    print(f"Found {len(files)} image files.")

    # Perceptual Hash every image
    hashes: dict[Path, int] = {}
    failed: list[Path] = []
    for i, p in enumerate(files):
        try:
            with Image.open(p) as img:
                hashes[p] = int(str(imagehash.phash(img.convert("RGB"))), 16)
        except (OSError, ValueError):
            failed.append(p)
        if i and i % 2000 == 0:
            print(i)

    # Print unreadable files
    print(f"Unreadable images: {len(failed)}")
    for p in failed:
        print(f"{p.relative_to(ROOT)}")

    # Build the index for comparing images
    # Only compare images if they are the same crop
    buckets: dict[tuple[str, int, int], list[Path]] = defaultdict(list)
    for p, h in hashes.items():
        crop = p.relative_to(RAW).parts[-3]
        for bi, b in enumerate(bands(h)):
            buckets[(crop, bi, b)].append(p)

    # Remove the duplicate images in the bucket
    # dupes[image to remove, image to keep]
    dupes: dict[Path, Path] = {}
    # For every bucket
    for group in buckets.values():
        # If there is only one image in the group, skip
        if len(group) < 2:
            continue
        for img_to_remove, img_to_keep in enumerate(group):
            # If the img to keep is already marked to be removed, skip
            if img_to_keep in dupes:
                continue
            for next_image in group[img_to_remove+1:]:
                # If the next img is already marked to be removed or is the img to keep, skip
                if next_image in dupes or img_to_keep == next_image:
                    continue
                # If the hash of the next img and img to keep are too similar,
                # then remove next img.
                if bin(hashes[img_to_keep] ^ hashes[next_image]).count("1") <= THRESHOLD:
                    dupes[next_image] = img_to_keep

    # Move the duplicate images to the dupes folder
    # Write a report about the moving
    DUPES.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kept", "removed"])
        for removed, kept in sorted(dupes.items()):
            writer.writerow([str(kept.relative_to(ROOT)), str(removed.relative_to(ROOT))])
            dest = DUPES / removed.relative_to(RAW)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(removed), str(dest))

    # Tally the number of images removed in each class
    per_class: dict[str, int] = defaultdict(int)
    for removed in dupes:
        per_class[str(removed.relative_to(RAW).parts[-2])] += 1
    print(f"removed {len(dupes)} dupes")
    for k, v in sorted(per_class.items()):
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()