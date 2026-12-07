
# Author: Diwen Chen

# Builds and returns a ResNet-18 model.
# It trains on one head: class/disease combined.

import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


def resnet18(num_classes: int, pretrained: bool = True) -> nn.Module:

    # Get the pretrained weights from the IMAGENET1K dataset
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None

    # Initialize the resnet18 model with grabbed weights
    model = models.resnet18(weights=weights)

    # Change the final layer to output 22 classes instead
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model