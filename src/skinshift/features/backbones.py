"""Frozen pretrained backbones that turn an image into one feature vector."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torchvision import transforms

from skinshift.hub import model_source

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    source: str
    """`timm` or `transformers`."""
    model_id: str
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    family: str
    """Short description used in reports: architecture and how it was pretrained."""


BACKBONES: dict[str, BackboneSpec] = {
    spec.name: spec
    for spec in (
        BackboneSpec(
            "efficientnet_b3",
            "timm",
            "timm/efficientnet_b3.ra2_in1k",
            288,
            IMAGENET_MEAN,
            IMAGENET_STD,
            "CNN, supervised ImageNet-1k",
        ),
        BackboneSpec(
            "dinov3_convnext_tiny",
            "transformers",
            "facebook/dinov3-convnext-tiny-pretrain-lvd1689m",
            224,
            IMAGENET_MEAN,
            IMAGENET_STD,
            "CNN, self-supervised LVD-1689M",
        ),
        BackboneSpec(
            "dinov3_vitb16",
            "transformers",
            "facebook/dinov3-vitb16-pretrain-lvd1689m",
            224,
            IMAGENET_MEAN,
            IMAGENET_STD,
            "ViT, self-supervised LVD-1689M",
        ),
        BackboneSpec(
            "siglip2_base",
            "transformers",
            "google/siglip2-base-patch16-224",
            224,
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5),
            "ViT, image-text contrastive",
        ),
    )
}


def preprocess(spec: BackboneSpec) -> Callable:
    """Resize the short side, centre-crop a square, normalise with the backbone's statistics."""
    return transforms.Compose(
        [
            transforms.Resize(spec.image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(spec.image_size),
            transforms.ToTensor(),
            transforms.Normalize(spec.mean, spec.std),
        ]
    )


class FeatureExtractor(nn.Module):
    """Wrap a backbone so forward(images) returns one pooled vector per image."""

    def __init__(self, spec: BackboneSpec) -> None:
        super().__init__()
        self.spec = spec
        if spec.source == "timm":
            import timm

            self.model = timm.create_model(
                f"hf-hub:{spec.model_id}", pretrained=True, num_classes=0
            )
        elif spec.name.startswith("siglip"):
            from transformers import SiglipVisionModel

            self.model = SiglipVisionModel.from_pretrained(model_source(spec.model_id))
        else:
            from transformers import AutoModel

            self.model = AutoModel.from_pretrained(model_source(spec.model_id))
        self.model.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.spec.source == "timm":
            return self.model(images)
        # DINOv3 and SigLIP expose the pooled image embedding as pooler_output.
        return self.model(pixel_values=images).pooler_output
