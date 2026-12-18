import torch
from torch import nn


class CustomCNN(nn.Module):
    def __init__(self, num_classes: int = 9, dropout: float = 0.25) -> None:
        super().__init__()
        if num_classes != 9:
            raise ValueError("CustomCNN requires 9 fixed output classes")

        channels = (3, 32, 64, 128, 256, 256)
        blocks = []
        for in_channels, out_channels in zip(channels[:-1], channels[1:]):
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2),
                    nn.Dropout2d(dropout),
                )
            )
        self.features = nn.ModuleList(blocks)
        self.final_conv = nn.Conv2d(channels[-1], channels[-1], kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.features:
            x = block(x)
        x = torch.relu(self.final_conv(x))
        x = self.pool(x)
        return self.classifier(x)
