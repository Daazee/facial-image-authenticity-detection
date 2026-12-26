import torch.nn as nn
from torchvision import models


class FacialImageClassifierResNet18(nn.Module):
    def __init__(self, size_inner=256, droprate=0.3, num_classes=2):
        super().__init__()

        self.base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        for param in self.base_model.parameters():
            param.requires_grad = False

        self.base_model.fc = nn.Identity()
        self.inner = nn.Linear(512, size_inner)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(droprate)
        self.output_layer = nn.Linear(size_inner, num_classes)

    def forward(self, x):
        x = self.base_model(x)
        x = self.inner(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.output_layer(x)
