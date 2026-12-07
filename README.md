# CS4343 Deep Learning Project
Team 6, the Stardew Farmers

Members: Diwen Chen, Karinne Aiello, Logan Ranji

Data: https://data.mendeley.com/datasets/bwh3zbpkpv/1

## Setup
1. In the terminal, run `python -m venv .venv` to create the virtual environment. 
2. On Linux or Mac, run `source .venv/bin/activate` to change the PATH. On Windows, run `.venv\Scripts\activate` to change the PATH. 
2. Run `pip install -r requirements.txt` to install most of the dependencies. 
3. Install PyTorch for your hardware - run only one of them:
    - Nvidia GPU: `pip install -r requirements-torch-cu134.txt`
    - CPU only: `pip install -r requirements-torch-cpu.txt`
    - If your CUDA version is not cu134, make a requirements-torch-[YOUR VERSION].txt 
4. Download the raw images from <https://data.mendeley.com/datasets/bwh3zbpkpv/1> into `data/raw/`. 
The folder structure can be data/raw/Cashew, data/raw/Cassava, data/raw/Maize, data/raw/Tomato. 
5. Read DiwenSetup.txt

## Structure
- `data/` — Store image data
- `src/models/` — Store models
- `src/train.py` — Training script
- `configs/` — Tweak training configs

```
├── src/
│   ├── data			# Stores image data
│   │   ├── dedup.py		# Removes duplicate images
│   │   ├── move_broken.py	# Removes broken images
│   │   ├── split.py		# Splits the images into sets
│   │   ├── datasets.py		# Loads with CSVs and loaders
│   │   ├── transforms.py	# Details transformations for data augmentation
│   ├── models			# Stores models
│   │   ├── toy_cnn.py		# Defines a simple model
│   ├── preview_augment.py	# Visualizes what the augmentations look like
│   └── smoke.py		# Smoke test ensuring pipeline works
│
├── data/manifests		# Train/val/test split CSVs
│   ├── .gitkeep
│   ├── SHA256SUMS
│   ├── test.csv
│   ├── train.csv
│   └── val.csv
│
├── README.md
├── requirements-torch-cpu.txt
├── requirements-torch-cu134.txt
├── requirements.txt
├── .gitignore
├── DiwenSetup.txt
```
