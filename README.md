# CS4343 Deep Learning Final Project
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
The folder structure should be data/raw/Cashew, data/raw/Cassava, data/raw/Maize, data/raw/Tomato.

## Run
1. To train, run `python src/train.py`. 
2. You may add flags to the run to modify it. An example is `python src/train.py --tag sample --epochs 10 --batch_size 32 --lr 0.01`. 
3. You may read the parse_args() function in src/train.py to learn more flags.
4. After the run is complete, you should see the outputs in the runs folder, results.csv, and the terminal.

## Structure
```
data
   /manifests		# Train/val/test split CSVs
      .gitkeep
      SHA256SUMS
      test.csv
      train.csv
      val.csv

runs
   /terminal      # Contains the terminal output of some runs
        

src/
│   ├── data			      # Data processing scripts
│   │   ├── dedup.py		  # Removes duplicate images
│   │   ├── move_broken.py	  # Removes broken images
│   │   ├── split.py		  # Splits the images into sets
│   │   ├── transforms.py	  # Details transformations for data augmentation
│   ├── models			      # Stores models
│   │   ├── toy_cnn.py		  # Defines a smoke model 
            resnet18.py       # Defines the pretrained ResNet18 model
│   ├── preview_augment.py	  # Visualizes what the augmentations look like
│   └── smoke.py		      # Smoke test ensuring pipeline works
        train.py              # Actual training script

├── README.md                       
├── requirements-torch-cpu.txt      # Torch requirement when using cpu
├── requirements-torch-cu134.txt    # Torch requirement when using cuda 134
├── requirements.txt                # Other requirements
├── .gitignore
    results.csv                     # Records the results of all notable runs
```
