"""ResNet18 classifier with a new output layer."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes, pretrained=True):
    """Return a ResNet18 whose final layer outputs one logit per class.

    The model returns raw logits. Softmax is applied by the loss during training and
    explicitly at prediction time.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
