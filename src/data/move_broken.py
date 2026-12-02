
# Author: Diwen Chen
# This file moves the unreadable images to the broken folder.

import shutil
from pathlib import Path
from PIL import Image

# Define the working directory
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
BROKEN = ROOT / "data" / "broken"
EXTS = {".jpg", ".jpeg", ".png"}

# Move the unreadable images to the broken folder
moved_images = 0
for p in sorted(RAW.rglob("*")):
    # If the file is not an image, skip
    if p.suffix.lower() not in EXTS:
        continue
    try:
        with Image.open(p) as img:
            img.convert("RGB").load()
    except (OSError, ValueError):
        dest = BROKEN / p.relative_to(RAW)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))
        moved_images += 1

print(f"Moved {moved_images} broken images.")
