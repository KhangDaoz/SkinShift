"""Frozen image backbones and their preprocessing (ADR 0002)."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    source: str  # "timm" or "hf"
    model_id: str
    image_size: int
    dim: int
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


BACKBONES = {
    spec.name: spec
    for spec in (
        BackboneSpec("efficientnet_b3", "timm", "timm/efficientnet_b3.ra2_in1k", 288, 1536),
        BackboneSpec(
            "dinov3_convnext_tiny",
            "hf",
            "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
            224,
            768,
        ),
        BackboneSpec("dinov3_vitb16", "hf", "facebook/dinov3-vitb16-pretrain-lvd1689m", 224, 768),
        BackboneSpec(
            "siglip2_base",
            "hf",
            "google/siglip2-base-patch16-224",
            224,
            768,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    )
}


class _HFPooled(nn.Module):
    """Return `pooler_output` of a Hugging Face vision model."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).pooler_output


def load_backbone(name: str) -> tuple[nn.Module, Callable[[Image.Image], torch.Tensor]]:
    """Model in eval mode and the transform: bicubic resize of the short side, centre crop."""
    spec = BACKBONES[name]
    if spec.source == "timm":
        import timm

        model = timm.create_model(spec.model_id.split("/")[1], pretrained=True, num_classes=0)
        if tuple(model.pretrained_cfg["mean"]) != spec.mean:
            raise ValueError(f"{name}: normalisation differs from timm's pretrained config")
    else:
        from transformers import AutoModel

        full = AutoModel.from_pretrained(spec.model_id)
        model = _HFPooled(full.vision_model if hasattr(full, "vision_model") else full)
    transform = transforms.Compose(
        [
            transforms.Resize(
                spec.image_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            ),
            transforms.CenterCrop(spec.image_size),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )
    return model.eval(), transform
