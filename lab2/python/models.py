import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class NormalizedModel(nn.Module):
    """Wraps a classifier so that ImageNet normalization is baked into the
    ONNX graph.  Unity/Barracuda can then feed raw [0,1] RGB tensors."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.backbone(x)


class CatSegmentationMobileNetSmall(nn.Module):
    """Lightweight binary segmentation for Unity Barracuda: ImageNet MobileNetV3-Small
    encoder + 1x1 head + bilinear upsample. ONNX is small (~few–15 MB) vs DeepLab.

    Output logits [N, num_classes, H, W] at full resolution (same as input size).
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

        m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.encoder = m.features
        self.head = nn.Conv2d(576, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(x)
        logits = self.head(feat)
        logits = F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits


class SegmentationLogitsWrapper(nn.Module):
    """Normalization + logits only (no argmax). Barracuda handles Conv/Resize; ArgMax often fails."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.backbone(x)


class SegmentationWrapper(nn.Module):
    """Legacy DeepLab wrapper: normalization + DeepLab logits + argmax (not ideal for Barracuda)."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        out = self.backbone(x)["out"]
        mask = out.argmax(dim=1, keepdim=True).float()
        return mask
