"""Visual encoders for the legacy fixture and real six-class recognition."""

import torch
from torch import nn

from simulation.dataset_protocol import CLASS_NAMES


class VisualEncoder(nn.Module):
    """Map two image statistics to a small trainable embedding."""

    def __init__(self, embedding_dim: int = 8) -> None:
        super().__init__()
        self.projection = nn.Linear(2, embedding_dim)

    def forward(self, image_statistics: torch.Tensor) -> torch.Tensor:
        return self.projection(image_statistics)


class ResNet18Classifier(nn.Module):
    """ImageNet ResNet18 with a six-class head and frozen BatchNorm layers.

    ``backbone.fc`` is the classifier; its input is the pooled 512-dimensional
    visual embedding. All parameters remain named under ``backbone`` in saved
    checkpoints. Head training is the initial stage.
    """

    architecture = "resnet18"
    embedding_dim = 512
    class_names = CLASS_NAMES

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Linear(self.embedding_dim, len(self.class_names))
        self.set_training_stage("head")

    def set_training_stage(self, stage: str) -> None:
        """Enable the head, or layer3/layer4 plus the head, with BN fixed."""
        if stage not in ("head", "finetune"):
            raise ValueError("training stage must be 'head' or 'finetune'")
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        trainable_modules = [self.backbone.fc]
        if stage == "finetune":
            trainable_modules += [self.backbone.layer3, self.backbone.layer4]
        for module in trainable_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        self.training_stage = stage
        self._freeze_batch_norm()

    def _freeze_batch_norm(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                for parameter in module.parameters():
                    parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        """Keep BN statistics frozen even when the outer trainer calls train()."""
        super().train(mode)
        self._freeze_batch_norm()
        return self

    def forward_with_embedding(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        backbone = self.backbone
        value = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
        value = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(value))))
        embedding = torch.flatten(backbone.avgpool(value), 1)
        return backbone.fc(embedding), embedding

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.forward_with_embedding(images)[0]
