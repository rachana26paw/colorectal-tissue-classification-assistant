from torch import nn
from torchvision import models


def build_convnext_tiny(num_classes: int = 9, pretrained: bool = True) -> nn.Module:
    if num_classes != 9:
        raise ValueError("ConvNeXt-Tiny requires 9 fixed output classes")
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    model.classifier[2] = nn.Linear(768, num_classes)
    return model


def configure_finetuning(model: nn.Module, ft_mode: str) -> None:
    if ft_mode not in {"head_only", "two_stage"}:
        raise ValueError("ft_mode must be 'head_only' or 'two_stage'")
    if ft_mode == "head_only":
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
