# src/defenses.py
#
# Implements two defenses against adversarial attacks:
#
#   1. Adversarial Training    — retrain the model using a mix of clean and
#                                adversarial examples so it becomes robust
#   2. Input Preprocessing     — apply Gaussian blur or JPEG compression to
#                                incoming images to remove adversarial noise
#
# Also provides evaluate_defense() to compare robustness before vs after.
#
# Usage:
#   from defenses import adversarial_training, preprocess_defense, evaluate_defense

import io
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from PIL import Image, ImageFilter
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

from attacks import fgsm_attack, pgd_attack, evaluate_attack
from utils import log_epoch, save_results_csv


# ------------------------------------------------------------------
# Defense 1: Adversarial Training
# ------------------------------------------------------------------

def adversarial_training(
    model,
    train_loader: DataLoader,
    attack_fn,                  # e.g. fgsm_attack or pgd_attack (callable)
    device,
    epochs: int = 5,
    adv_ratio: float = 0.5,
    lr: float = 0.001,
):
    """
    Retrain a model on a mixture of clean and adversarial examples.

    Each batch is split: (1 - adv_ratio) clean + adv_ratio adversarial.
    Training on adversarial examples forces the model to become robust.

    Args:
        model:       the model to harden (will be modified in-place)
        train_loader: DataLoader with clean training data
        attack_fn:   a function(model) → torchattacks attack object
                     called each epoch so the attack always uses the latest weights
        device:      torch.device
        epochs:      number of adversarial training epochs
        adv_ratio:   fraction of each batch that is adversarial (0.0–1.0)
        lr:          learning rate for fine-tuning

    Returns:
        model with updated (hardened) weights
        history: list of per-epoch metric dicts
    """
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = []

    for epoch in range(1, epochs + 1):
        print(f"\n[adv_train] Epoch {epoch}/{epochs}")

        # Rebuild attack each epoch using the current model weights
        attack = attack_fn(model)

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # --- Split batch into clean and adversarial ---
            n_adv = int(images.size(0) * adv_ratio)
            clean_imgs = images[:images.size(0) - n_adv]
            adv_source  = images[images.size(0) - n_adv:]
            adv_labels  = labels[images.size(0) - n_adv:]

            adv_imgs = attack(adv_source, adv_labels)

            # Combine clean + adversarial into one batch
            mixed_images = torch.cat([clean_imgs, adv_imgs], dim=0)
            mixed_labels = labels   # labels order matches

            # --- Standard training step ---
            optimizer.zero_grad()
            outputs = model(mixed_images)
            loss = criterion(outputs, mixed_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * mixed_images.size(0)
            total_correct += (outputs.argmax(dim=1) == mixed_labels).sum().item()
            total_samples += mixed_images.size(0)

        avg_loss = total_loss / total_samples
        accuracy = total_correct / total_samples

        record = {"epoch": epoch, "adv_train_loss": round(avg_loss, 4),
                  "adv_train_acc": round(accuracy, 4)}
        history.append(record)
        log_epoch(record)

    print("[adv_train] Adversarial training complete.")
    return model, history


# ------------------------------------------------------------------
# Defense 2: Input Preprocessing
# ------------------------------------------------------------------

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def denormalize_mnist(img: torch.Tensor) -> torch.Tensor:
    """Convert a normalized MNIST tensor to pixel space [0, 1]."""
    return (img * MNIST_STD + MNIST_MEAN).clamp(0, 1)


def normalize_mnist(img: torch.Tensor) -> torch.Tensor:
    """Convert a pixel-space MNIST tensor back to normalized model input."""
    return (img - MNIST_MEAN) / MNIST_STD


def gaussian_blur_defense(images: torch.Tensor, kernel_size: int = 3,
                           sigma: float = 1.0) -> torch.Tensor:
    """
    Apply Gaussian blur to a batch of images to smooth out adversarial noise.

    Args:
        images:      tensor of shape [batch, C, H, W] in range [0, 1]
        kernel_size: blur kernel size (must be odd, e.g. 3 or 5)
        sigma:       Gaussian standard deviation (higher = more blurring)

    Returns:
        Blurred tensor of same shape
    """
    blur = transforms.GaussianBlur(kernel_size=kernel_size, sigma=sigma)
    result = []

    for img in images:
        # Apply image preprocessing in pixel space, then restore MNIST normalization.
        img_unnorm = denormalize_mnist(img)
        blurred = blur(img_unnorm)
        result.append(normalize_mnist(blurred))

    return torch.stack(result).to(images.device)


def jpeg_compression_defense(images: torch.Tensor, quality: int = 75) -> torch.Tensor:
    """
    Simulate JPEG compression/decompression to reduce adversarial perturbations.
    JPEG quantization tends to round away small high-frequency noise (like FGSM).

    Args:
        images:  tensor of shape [batch, 1, H, W], values in [-1, 1] (normalized)
        quality: JPEG quality 1–95 (lower = more compression = more smoothing)

    Returns:
        Tensor of same shape after encode-decode cycle
    """
    result = []
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()

    for img in images:
        # Un-normalize from MNIST stats so pixel values fall in [0, 1]
        img_unnorm = denormalize_mnist(img)

        pil_img = to_pil(img_unnorm)

        # Encode to JPEG bytes in memory (no disk I/O)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        pil_img_compressed = Image.open(buffer).convert("L")

        tensor = to_tensor(pil_img_compressed)  # [1, H, W], values in [0, 1]

        # Re-normalize back to MNIST stats
        tensor = normalize_mnist(tensor)

        result.append(tensor)

    return torch.stack(result).to(images.device)


def median_filter_jpeg_defense(images: torch.Tensor, quality: int = 60,
                               filter_size: int = 3) -> torch.Tensor:
    """
    Apply median denoising followed by JPEG compression in pixel/PIL space.
    """
    result = []
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()

    for img in images:
        img_unnorm = denormalize_mnist(img)
        pil_img = to_pil(img_unnorm)
        filtered = pil_img.filter(ImageFilter.MedianFilter(size=filter_size))

        buffer = io.BytesIO()
        filtered.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        compressed = Image.open(buffer).convert("L")

        tensor = normalize_mnist(to_tensor(compressed))
        result.append(tensor)

    return torch.stack(result).to(images.device)


def preprocess_defense(images: torch.Tensor, method: str = "blur") -> torch.Tensor:
    """
    Apply a preprocessing defense to a batch of images.

    Args:
        images: tensor [batch, C, H, W]
        method: "blur", "jpeg", or "median_jpeg"

    Returns:
        Preprocessed tensor
    """
    if method == "blur":
        return gaussian_blur_defense(images)
    elif method == "jpeg":
        return jpeg_compression_defense(images)
    elif method == "median_jpeg":
        return median_filter_jpeg_defense(images)
    else:
        raise ValueError(f"Unknown preprocessing method '{method}'. "
                         f"Use 'blur', 'jpeg', or 'median_jpeg'.")


# ------------------------------------------------------------------
# Defense evaluation
# ------------------------------------------------------------------

def evaluate_defense(model, attack, test_loader: DataLoader, device,
                     preprocess_method: str = None, max_batches: int = None):
    """
    Compare model robustness with and without a preprocessing defense.

    If preprocess_method is given, images are cleaned before being fed
    to the model; otherwise the model sees raw adversarial examples.

    Args:
        model:             trained (possibly hardened) model
        attack:            torchattacks attack object
        test_loader:       DataLoader with clean test images
        device:            torch.device
        preprocess_method: None, "blur", or "jpeg"
        max_batches:       limit evaluation to N batches

    Returns:
        dict with "before_defense" and "after_defense" accuracy metrics
    """
    print("\n[defense] Evaluating WITHOUT defense (raw adversarial)...")
    before_acc = evaluate_attack(model, attack, test_loader, device, max_batches)
    before = {
        "clean_accuracy": None,
        "adv_accuracy": before_acc,
        "adversarial_accuracy": before_acc,
        "defense_accuracy": before_acc,
        "attack_success_rate": 100.0 - before_acc,
        "confidence_drop": None,
    }

    if preprocess_method:
        print(f"\n[defense] Evaluating WITH defense: {preprocess_method}...")

        model.eval()
        total = 0
        correct_after = 0
        originally_correct = 0
        clean_confidence_sum = 0.0
        adv_confidence_sum = 0.0

        for batch_idx, (images, labels) in enumerate(test_loader):
            if max_batches and batch_idx >= max_batches:
                break

            images, labels = images.to(device), labels.to(device)

            with torch.no_grad():
                clean_logits = model(images)
                clean_probs = torch.softmax(clean_logits, dim=1)
                clean_preds = clean_logits.argmax(dim=1)

            correct_mask = (clean_preds == labels)
            if correct_mask.sum() == 0:
                continue

            correct_indices = torch.nonzero(correct_mask, as_tuple=False).squeeze(1)
            correct_images = images[correct_mask]
            correct_labels = labels[correct_mask]
            clean_confidence_sum += clean_probs[correct_indices, correct_labels].sum().item()
            originally_correct += correct_mask.sum().item()

            # Generate adversarial examples
            adv_images = attack(correct_images, correct_labels)

            with torch.no_grad():
                adv_logits = model(adv_images)
                adv_probs = torch.softmax(adv_logits, dim=1)
                batch_indices = torch.arange(correct_labels.size(0), device=device)
                adv_confidence_sum += adv_probs[batch_indices, correct_labels].sum().item()

            # Apply preprocessing defense
            defended_images = preprocess_defense(adv_images, method=preprocess_method)

            with torch.no_grad():
                defended_preds = model(defended_images).argmax(dim=1)

            correct_after += (defended_preds == correct_labels).sum().item()
            total += correct_images.size(0)

        after_acc = 100.0 * correct_after / originally_correct if originally_correct > 0 else 0.0
        confidence_drop = (
            (clean_confidence_sum - adv_confidence_sum) / originally_correct
            if originally_correct > 0 else 0.0
        )
        after = {
            "clean_accuracy": 100.0,
            "adv_accuracy": after_acc,
            "adversarial_accuracy": before_acc,
            "defense_accuracy": after_acc,
            "attack_success_rate": 100.0 - before_acc,
            "confidence_drop": confidence_drop,
        }

        print(f"[defense] Robustness rate before defense: "
              f"{before['adv_accuracy']:.2f}%")
        print(f"[defense] Robustness rate after  defense: "
              f"{after_acc:.2f}%")
    else:
        after = before
        print("[defense] No preprocessing method specified; "
              "showing adversarial training result only.")

    return {"before_defense": before, "after_defense": after}


# ------------------------------------------------------------------
# Quick demo when run as a script
# ------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    from data_loader import get_mnist_loaders
    from model import CustomCNN, load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_mnist_loaders(batch_size=32)

    model = CustomCNN().to(device)
    model_path = os.path.join("models", "custom_cnn.pt")

    if not os.path.exists(model_path):
        print(f"[defenses] Train the model first: python src/train.py --model cnn")
    else:
        model = load_model(model, model_path, device)
        fgsm = fgsm_attack(model)

        print("=== Blur preprocessing defense ===")
        evaluate_defense(model, fgsm, test_loader, device,
                         preprocess_method="blur", max_batches=5)
