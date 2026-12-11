"""Kiến trúc U-Net với encoder ResNet34 cho phân đoạn vùng bệnh lá ngô."""
from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34

try:
    from .config import ENCODER_CHANNELS, ENCODER_STRIDES
except ImportError:
    from config import ENCODER_CHANNELS, ENCODER_STRIDES


class ConvBlock(nn.Module):
    """[Conv3x3 -> BatchNorm -> ReLU] lặp `num_convs` lần, giữ nguyên H, W."""

    def __init__(self, in_channels: int, out_channels: int, num_convs: int = 2):
        super().__init__()
        layers, c = [], in_channels
        for _ in range(num_convs):
            layers += [
                nn.Conv2d(c, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
            c = out_channels
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsample x2 (bilinear) -> ghép [x, skip] -> ConvBlock -> Dropout2d (tùy chọn)."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            raise ValueError(
                f"Lệch kích thước: sau upsample {tuple(x.shape[-2:])} vs skip {tuple(skip.shape[-2:])}"
            )
        return self.drop(self.conv(torch.cat([x, skip], dim=1)))


class FinalBlock(nn.Module):
    """Khối decoder cuối (không có skip): upsample x2 -> ConvBlock -> Conv 1x1 ra logits."""

    def __init__(self, in_channels: int, mid_channels: int, num_classes: int):
        super().__init__()
        self.in_channels = in_channels
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_channels, mid_channels)
        self.head = nn.Conv2d(mid_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Cần [B, {self.in_channels}, H, W], nhận {tuple(x.shape)}")
        return self.head(self.conv(self.up(x)))


class ResNet34Encoder(nn.Module):
    """ResNet34 bỏ avgpool + fc, trả về 5 feature map đa tỉ lệ (1/2 -> 1/32)."""

    out_channels = ENCODER_CHANNELS
    strides = ENCODER_STRIDES

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.maxpool = backbone.maxpool
        self.layer1, self.layer2 = backbone.layer1, backbone.layer2
        self.layer3, self.layer4 = backbone.layer3, backbone.layer4
        del backbone

    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Cần [B, 3, H, W], nhận {tuple(x.shape)}")
        total = self.strides[-1]
        if x.shape[-2] % total != 0 or x.shape[-1] % total != 0:
            raise ValueError(f"H, W phải chia hết cho {total}, nhận {tuple(x.shape[-2:])}")
        stem = self.stem(x)
        f1 = self.layer1(self.maxpool(stem))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return stem, f1, f2, f3, f4


class UNetResNet34(nn.Module):
    """U-Net encoder ResNet34: [B,3,H,W] -> logits [B,C,H,W] (3 hoặc 5 lớp)."""

    def __init__(
        self,
        num_classes: int = 3,
        decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
        pretrained: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        if len(decoder_channels) != 5:
            raise ValueError(f"Cần 5 giá trị (dec4, dec3, dec2, dec1, final), nhận {len(decoder_channels)}")
        self.num_classes = num_classes
        self.decoder_channels = tuple(decoder_channels)
        self.dropout = float(dropout)
        self.encoder = ResNet34Encoder(pretrained=pretrained)

        stem_c, f1_c, f2_c, f3_c, f4_c = self.encoder.out_channels
        d4, d3, d2, d1, d0 = self.decoder_channels
        self.dec4 = DecoderBlock(f4_c, f3_c, d4, dropout=self.dropout)
        self.dec3 = DecoderBlock(d4, f2_c, d3, dropout=self.dropout)
        self.dec2 = DecoderBlock(d3, f1_c, d2, dropout=self.dropout * 0.5)
        self.dec1 = DecoderBlock(d2, stem_c, d1, dropout=0.0)
        self.final = FinalBlock(d1, d0, num_classes)

    @classmethod
    def from_config(cls, cfg) -> "UNetResNet34":
        return cls(
            num_classes=cfg.num_classes,
            decoder_channels=cfg.decoder_channels,
            pretrained=cfg.pretrained,
            dropout=float(getattr(cfg, "decoder_dropout", 0.0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stem, f1, f2, f3, f4 = self.encoder(x)
        d = self.dec4(f4, f3)
        d = self.dec3(d, f2)
        d = self.dec2(d, f1)
        d = self.dec1(d, stem)
        return self.final(d)

    def parameter_counts(self) -> Dict[str, int]:
        enc = sum(p.numel() for p in self.encoder.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"encoder": enc, "decoder_head": total - enc, "total": total}


def build_model(
    model_name: str = "unet_resnet34",
    num_classes: int = 3,
    decoder_channels: Sequence[int] = (256, 128, 64, 32, 16),
    pretrained: bool = True,
    dropout: float = 0.0,
) -> nn.Module:
    if model_name != "unet_resnet34":
        raise ValueError(f"Unsupported segmentation model: {model_name}")
    return UNetResNet34(
        num_classes=num_classes,
        decoder_channels=decoder_channels,
        pretrained=pretrained,
        dropout=dropout,
    )
