"""Classification models for the four corn leaf disease classes."""
from torch import nn

CLASS_NAMES = ("Healthy", "Common_Rust", "Gray_Leaf_Spot", "Blight")


class CornCNN(nn.Module):
    """Small convolutional baseline suitable for training from scratch."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.35), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, pretrained: bool = True, num_classes: int = len(CLASS_NAMES)):
    """Create a supported model. torchvision is needed for EfficientNet-B0."""
    if name == "cnn":
        return CornCNN(num_classes)
    if name != "efficientnet_b0":
        raise ValueError(f"Unsupported model {name!r}; choose cnn or efficientnet_b0")
    try:
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    except Exception as exc:
        raise RuntimeError("EfficientNet-B0 requires a compatible torchvision install; see requirements.txt") from exc
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
