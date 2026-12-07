
# Author: Diwen Chen

# This file is to transform raw image into trainable data.

from torchvision import transforms

# mean and std from ImageNet
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# pretrained weights are 224x224
SIZE = 224
RESIZE = 256

def get_transforms(train: bool) -> transforms.Compose:
    return transforms.Compose(
        [
            # Resize image to 256 x 256
            transforms.Resize(RESIZE),

            # Crop the image to the center 224 x 224
            transforms.CenterCrop(SIZE),

            # To tensor and normalize
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )