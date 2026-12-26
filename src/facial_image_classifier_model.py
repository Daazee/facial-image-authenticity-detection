import torch
import torch.nn as nn
from torchvision import models

class FacialImageClassifierResNet18(nn.Module):

    def __init__(self, size_inner=256, droprate=0.3, num_classes=2):
        super().__init__()

        # Load pretrained ResNet18
        self.base_model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Freeze pretrained weights
        for param in self.base_model.parameters():
            param.requires_grad = False

        # Remove original classification layer
        self.base_model.fc = nn.Identity()

        # Custom classification head
        self.inner = nn.Linear(512, size_inner)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(droprate)
        self.output_layer = nn.Linear(size_inner, num_classes)

    def forward(self, x):

        # Extract features using pretrained ResNet18
        x = self.base_model(x)

        # Custom classification head
        x = self.inner(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output_layer(x)

        return x