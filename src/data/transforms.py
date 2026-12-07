# This file contains the transformations for data augmentation

import torch
from torchvision import transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # mean and std from ImageNet from smoke.py


class AddGaussianNoise:
    # injects random noise onto an image
    def __init__(self, std=0.03, p=0.3):
        self.std, self.p = std, p

    def __call__(self, x):
        if torch.rand(1).item() < self.p:
            x = (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)
        return x


def get_transforms(train: bool, augment: bool):
    # use un-augmented pipeline like smoke.py if val/test data or no augmentation
    if not (train and augment):
        return transforms.Compose([
            transforms.Resize(256), # shrink so short side is 256px
            transforms.CenterCrop(224), # cut 224x244px square from center
            transforms.ToTensor(), # turn image into tensor
            transforms.Normalize(MEAN, STD), # rescale colors
        ])

    # otherwise, use the augmentation pipeline for training data
    return transforms.Compose([
        transforms.Resize(256),             # shrink so short side is 256px
        transforms.RandomHorizontalFlip(p=0.5), # 50% chance of flipping horizontally
        transforms.RandomVerticalFlip(p=0.5), # 50% chance of flipping vertically
        transforms.RandomAffine(degrees=20, scale=(0.9, 1.2)), # rotate up to 20 degrees & zoom btwn 90% & 120%
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02), # tweak brightness, contrast, saturation, hue
        transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2), # 20% chance of blurring
        transforms.CenterCrop(224), # cut 224x244px square from center
        transforms.ToTensor(), # turn image into tensor
        AddGaussianNoise(std=0.03, p=0.3), # 30% chance of adding random noise
        transforms.Normalize(MEAN, STD), # rescale colors
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), value=0), # 25% chance of erasing a random rectangle from the image
    ])