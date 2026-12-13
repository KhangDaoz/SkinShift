"""Frozen PyTorch backbones and their image preprocessing (ADR 0002)."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    source: str  # "timm" or "transformers"
    repo: str
    size: int
    dim: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


BACKBONES: dict[str, BackboneSpec] = {
    spec.name: spec
    for spec in (
        BackboneSpec(
            "efficientnet_b3", "timm", "timm/efficientnet_b3.ra2_in1k", 288, 1536,
            IMAGENET_MEAN, IMAGENET_STD,
        ),
        BackboneSpec(
            "dinov3_convnext_tiny", "transformers",
            "facebook/dinov3-convnext-tiny-pretrain-lvd1689m", 224, 768,
            IMAGENET_MEAN, IMAGENET_STD,
        ),
        BackboneSpec(
            "dinov3_vitb16", "transformers", "facebook/dinov3-vitb16-pretrain-lvd1689m", 224, 768,
            IMAGENET_MEAN, IMAGENET_STD,
        ),
        BackboneSpec(
            "siglip2_base", "transformers", "google/siglip2-base-patch16-224", 224, 768,
            (0.5, 0.5, 0.5), (0.5, 0.5, 0.5),
        ),
    )
}  # fmt: skip

PYTORCH_BACKBONES = tuple(BACKBONES)
ALL_BACKBONES = (*PYTORCH_BACKBONES, "derm_foundation")


def transform(spec: BackboneSpec) -> v2.Compose:
    """Resize the short side with bicubic, centre crop, normalise with the backbone's stats."""
    return v2.Compose(
        [
            v2.PILToTensor(),
            v2.Resize(spec.size, interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
            v2.CenterCrop(spec.size),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(spec.mean, spec.std),
        ]
    )


def local_weights(weights_dir: Path | None, repo: str) -> str:
    """Use a copy of the Hugging Face repo below weights_dir if there is one (Kaggle dataset)."""
    if weights_dir is not None:
        matches = sorted(weights_dir.rglob(repo.replace("/", "--")))
        if matches:
            return str(matches[0])
    return repo


class _HFPooled(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixels).pooler_output


def load_backbone(spec: BackboneSpec, weights_dir: Path | None) -> nn.Module:
    """Frozen model in eval mode that maps a normalised batch to one vector per image."""
    if spec.source == "timm":
        import timm

        model = timm.create_model(spec.repo.removeprefix("timm/"), pretrained=True, num_classes=0)
    elif spec.name.startswith("siglip"):
        from transformers import SiglipVisionModel

        model = _HFPooled(SiglipVisionModel.from_pretrained(local_weights(weights_dir, spec.repo)))
    else:
        from transformers import AutoModel

        model = _HFPooled(AutoModel.from_pretrained(local_weights(weights_dir, spec.repo)))
    model.eval().requires_grad_(False)
    return model


class ImageSet(torch.utils.data.Dataset):
    """Decode each image once and return one tensor per requested backbone."""

    def __init__(self, paths: list[Path], specs: list[BackboneSpec]) -> None:
        self.paths = paths
        self.transforms = {spec.name: transform(spec) for spec in specs}

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        with Image.open(self.paths[i]) as image:
            rgb = image.convert("RGB")
        return {name: tf(rgb) for name, tf in self.transforms.items()}
