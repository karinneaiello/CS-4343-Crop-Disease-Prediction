# CS4343 Deep Learning Project
Team 6, the Stardew Farmers

Members: Diwen Chen, Karinne Aiello, Logan Ranji, Jonah Weber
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