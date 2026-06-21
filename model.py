# src/model.py
#
# Defines the two models used in this project:
#
#   1. CustomCNN   — a simple 3-layer convolutional network built from scratch
#   2. ResNet18MNIST — pretrained ResNet18 adapted for grayscale MNIST input
#
# Both models output 10 class scores (digits 0–9).
# Weights are saved/loaded from models/ directory (gitignored — share via Drive).
#
# Usage:
#   from model import CustomCNN, ResNet18MNIST

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


# ------------------------------------------------------------------
# Model 1: Custom CNN (3-layer baseline)
# ------------------------------------------------------------------

class CustomCNN(nn.Module):
    """
    A simple 3-layer CNN designed for 28x28 grayscale (MNIST) input.

    Architecture:
        Conv2d(1→32) → ReLU → MaxPool
        Conv2d(32→64) → ReLU → MaxPool
        Conv2d(64→128) → ReLU
        Flatten → FC(128*5*5 → 256) → ReLU → Dropout → FC(256 → 10)
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.5):
        super(CustomCNN, self).__init__()

        # --- Convolutional layers ---
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32,
                               kernel_size=3, padding=1)   # 28x28 → 28x28
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64,
                               kernel_size=3, padding=1)   # 14x14 → 14x14
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128,
                               kernel_size=3, padding=1)   # 7x7 → 7x7 (no pool after)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # halves spatial dims

        # --- Fully connected layers ---
        # After conv1+pool: 32×14×14
        # After conv2+pool: 64×7×7
        # After conv3 (no pool): 128×5×5  ← wait, let's trace carefully:
        #   Input: 1×28×28
        #   conv1(pad=1): 32×28×28 → pool: 32×14×14
        #   conv2(pad=1): 64×14×14 → pool: 64×7×7
        #   conv3(pad=1): 128×7×7  (no pool, so stays 7×7)
        #   Flatten: 128*7*7 = 6272
        self.fc1 = nn.Linear(128 * 7 * 7, 256)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        # x shape: [batch, 1, 28, 28]

        x = self.pool(F.relu(self.conv1(x)))   # [batch, 32, 14, 14]
        x = self.pool(F.relu(self.conv2(x)))   # [batch, 64, 7, 7]
        x = F.relu(self.conv3(x))              # [batch, 128, 7, 7]

        x = x.view(x.size(0), -1)             # flatten → [batch, 6272]

        x = F.relu(self.fc1(x))               # [batch, 256]
        x = self.dropout(x)
        x = self.fc2(x)                        # [batch, 10]

        return x   # raw logits (use CrossEntropyLoss which applies softmax)


# ------------------------------------------------------------------
# Model 2: ResNet18 with transfer learning for MNIST
# ------------------------------------------------------------------

class ResNet18MNIST(nn.Module):
    """
    ResNet18 pretrained on ImageNet, adapted for MNIST.

    Changes from the default ResNet18:
    - First conv layer accepts 1-channel (grayscale) input instead of 3-channel RGB
    - Final fully connected layer outputs 10 classes instead of 1000
    - Input is upsampled from 28x28 to 224x224 internally so ResNet layers work properly
    """

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super(ResNet18MNIST, self).__init__()

        # Load pretrained ResNet18 backbone
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        self.resnet = tv_models.resnet18(weights=weights)

        # Replace first conv: 3-channel RGB → 1-channel grayscale
        # Keep same kernel_size, stride, padding as original so spatial dims are unchanged
        self.resnet.conv1 = nn.Conv2d(
            in_channels=1, out_channels=64,
            kernel_size=7, stride=2, padding=3, bias=False
        )

        # Replace final classifier: 512 features → 10 digit classes
        in_features = self.resnet.fc.in_features   # 512 for ResNet18
        self.resnet.fc = nn.Linear(in_features, num_classes)

        # Upsample layer — ResNet expects at least 224x224; MNIST is only 28x28
        self.upsample = nn.Upsample(size=(224, 224), mode="bilinear",
                                    align_corners=False)

    def forward(self, x):
        # x shape: [batch, 1, 28, 28]
        x = self.upsample(x)        # [batch, 1, 224, 224]
        x = self.resnet(x)          # [batch, 10]
        return x


# ------------------------------------------------------------------
# Helper: save and load model weights
# ------------------------------------------------------------------

def save_model(model: nn.Module, path: str):
    """Save model weights to a .pt file."""
    torch.save(model.state_dict(), path)
    print(f"[model] Saved weights → {path}")


def load_model(model: nn.Module, path: str, device: torch.device):
    """Load weights from a .pt file into an existing model instance."""
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"[model] Loaded weights ← {path}")
    return model


# ------------------------------------------------------------------
# Quick sanity-check: forward pass with a random batch
# ------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(4, 1, 28, 28).to(device)

    # Test CustomCNN
    cnn = CustomCNN().to(device)
    out = cnn(dummy_input)
    print(f"CustomCNN output shape: {out.shape}")   # expect [4, 10]

    # Test ResNet18MNIST
    resnet = ResNet18MNIST(pretrained=False).to(device)
    out = resnet(dummy_input)
    print(f"ResNet18MNIST output shape: {out.shape}")  # expect [4, 10]
