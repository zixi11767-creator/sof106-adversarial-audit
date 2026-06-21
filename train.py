# src/train.py
#
# Training loop for both models (CustomCNN and ResNet18MNIST).
# Saves trained weights to models/ directory (gitignored — share via Google Drive).
#
# Run from the project root:
#   python src/train.py --model cnn
#   python src/train.py --model resnet
#
# Outputs:
#   models/custom_cnn.pt      — CustomCNN weights
#   models/resnet18_mnist.pt  — ResNet18MNIST weights

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import get_mnist_loaders
from model import CustomCNN, ResNet18MNIST, save_model
from utils import compute_accuracy, log_epoch


# ------------------------------------------------------------------
# Constants — feel free to adjust
# ------------------------------------------------------------------

MODELS_DIR = "models/"
EPOCHS = 10
LEARNING_RATE = 0.001


# ------------------------------------------------------------------
# Core training function
# ------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    """
    Run a single training epoch.

    Returns:
        avg_loss: average cross-entropy loss over all batches
        accuracy: fraction of correctly classified samples
    """
    model.train()   # enable dropout, batchnorm in training mode

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        # --- Forward pass ---
        optimizer.zero_grad()           # clear gradients from last step
        outputs = model(images)         # raw logits: [batch, 10]
        loss = criterion(outputs, labels)

        # --- Backward pass ---
        loss.backward()                 # compute gradients
        optimizer.step()               # update weights

        # --- Accumulate metrics ---
        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += images.size(0)

        if batch_idx % 100 == 0:
            print(f"  Batch [{batch_idx}/{len(loader)}]  "
                  f"Loss: {loss.item():.4f}")

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    """
    Evaluate model on a data loader (no gradient updates).

    Returns:
        avg_loss, accuracy
    """
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total_samples += images.size(0)

    avg_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return avg_loss, accuracy


# ------------------------------------------------------------------
# Full training pipeline
# ------------------------------------------------------------------

def train(model_name: str = "cnn", epochs: int = EPOCHS):
    """
    Train the specified model end-to-end and save weights.

    Args:
        model_name: "cnn" for CustomCNN, "resnet" for ResNet18MNIST
        epochs:     number of training epochs
    """
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Detect hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")

    # Load data
    train_loader, test_loader = get_mnist_loaders()

    # Build model
    if model_name == "cnn":
        model = CustomCNN().to(device)
        save_path = os.path.join(MODELS_DIR, "custom_cnn.pt")
    elif model_name == "resnet":
        model = ResNet18MNIST(pretrained=True).to(device)
        save_path = os.path.join(MODELS_DIR, "resnet18_mnist.pt")
    else:
        raise ValueError(f"Unknown model '{model_name}'. Use 'cnn' or 'resnet'.")

    print(f"[train] Model: {model_name} | Params: "
          f"{sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Learning rate scheduler: halves LR if val loss plateaus for 2 epochs
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    history = []

    # --- Training loop ---
    for epoch in range(1, epochs + 1):
        print(f"\n=== Epoch {epoch}/{epochs} ===")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        scheduler.step(val_loss)

        record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        }
        history.append(record)
        log_epoch(record)   # prints a formatted summary line via utils

    # Save weights
    save_model(model, save_path)

    # Save training history to CSV
    from utils import save_results_csv
    csv_path = os.path.join("results", f"train_history_{model_name}.csv")
    save_results_csv(history, csv_path)

    print(f"\n[train] Done. Final val accuracy: {history[-1]['val_acc']:.4f}")
    return model, history


# ------------------------------------------------------------------
# CLI entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model on MNIST")
    parser.add_argument(
        "--model",
        choices=["cnn", "resnet"],
        default="cnn",
        help="Which model to train: 'cnn' (CustomCNN) or 'resnet' (ResNet18MNIST)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help=f"Number of training epochs (default: {EPOCHS})"
    )
    args = parser.parse_args()

    train(model_name=args.model, epochs=args.epochs)
