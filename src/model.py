"""EfficientNet-B3 melanoma classifier with optional metadata fusion and multi-sample dropout.

Adapted from the SIIM-ISIC 2020 winning solution (Ha et al., 2020): an ImageNet-pretrained
backbone, a two-layer metadata branch concatenated with the image features, and five dropout
views sharing one linear classifier whose logits are averaged.
"""
import torch
from torch import nn
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3

from .utils import DEVICE


class MelanomaNet(nn.Module):
    """EfficientNet-B3 with optional metadata fusion and multi-sample dropout."""

    def __init__(self, n_meta=0, pretrained=True, n_dropout_views=5, dropout=0.50):
        super().__init__()
        weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if pretrained else None
        encoder = efficientnet_b3(weights=weights)
        image_dim = encoder.classifier[1].in_features   # 1536 features after pooling
        self.backbone = encoder.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.meta_net = None
        fused_dim = image_dim
        if n_meta > 0:
            self.meta_net = nn.Sequential(
                nn.Linear(n_meta, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(0.30),
                nn.Linear(512, 128), nn.BatchNorm1d(128), nn.SiLU(),
            )
            fused_dim += 128
        self.dropouts = nn.ModuleList(nn.Dropout(dropout) for _ in range(n_dropout_views))
        self.classifier = nn.Linear(fused_dim, 1)

    def forward(self, images, metadata):
        features = self.pool(self.backbone(images)).flatten(1)
        if self.meta_net is not None:
            features = torch.cat([features, self.meta_net(metadata)], dim=1)
        logits = [self.classifier(drop(features)) for drop in self.dropouts]
        return torch.stack(logits).mean(dim=0).squeeze(1)   # one melanoma logit per image


def set_backbone_trainable(model, trainable):
    """Freeze or unfreeze the backbone (frozen during the warm-up epochs)."""
    for parameter in model.backbone.parameters():
        parameter.requires_grad = trainable


def build_model(n_meta, dropout, pretrained=True):
    """Build the model on the active device in channels-last layout (faster convolutions)."""
    model = MelanomaNet(n_meta=n_meta, pretrained=pretrained, dropout=dropout)
    return model.to(DEVICE, memory_format=torch.channels_last)
