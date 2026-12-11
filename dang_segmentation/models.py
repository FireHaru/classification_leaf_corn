"""U-Net with an ImageNet ResNet34 encoder for corn-leaf masks."""
import torch
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.block = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x, skip):
        x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat((x, skip), dim=1))


class UNetResNet34(nn.Module):
    """Three-class U-Net: 0 background, 1 target leaf, 2 visible disease."""
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        encoder = resnet34(weights=weights)
        self.stem_conv = encoder.conv1
        self.stem_bn = encoder.bn1
        self.stem_relu = encoder.relu
        self.stem_pool = encoder.maxpool
        self.encoder1 = encoder.layer1  # 64 channels, 1/4 resolution
        self.encoder2 = encoder.layer2  # 128 channels, 1/8
        self.encoder3 = encoder.layer3  # 256 channels, 1/16
        self.encoder4 = encoder.layer4  # 512 channels, 1/32

        self.center = ConvBlock(512, 256)
        self.up3 = UpBlock(256, 256, 192)
        self.up2 = UpBlock(192, 128, 128)
        self.up1 = UpBlock(128, 64, 96)
        self.up0 = UpBlock(96, 64, 64)
        self.head = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[-2:]
        x0 = self.stem_relu(self.stem_bn(self.stem_conv(x)))  # 64, 1/2
        x1 = self.encoder1(self.stem_pool(x0))                # 64, 1/4
        x2 = self.encoder2(x1)                               # 128, 1/8
        x3 = self.encoder3(x2)                               # 256, 1/16
        x4 = self.encoder4(x3)                               # 512, 1/32
        x = self.center(x4)
        x = self.up3(x, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)
        x = self.up0(x, x0)
        x = nn.functional.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(x)


def build_model(pretrained=True, num_classes=3):
    return UNetResNet34(num_classes=num_classes, pretrained=pretrained)
