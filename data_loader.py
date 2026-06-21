# src/data_loader.py
#
# Handles all data loading and preprocessing for the project.
# - Downloads MNIST automatically via torchvision
# - Provides a function to build synthetic multi-digit images
#   (e.g. "100", "1500") to simulate bank check dollar amounts
#
# Usage:
#   from data_loader import get_mnist_loaders, make_multidigit_image

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from PIL import Image
import numpy as np


# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

DATA_DIR = "data/"          # MNIST will be downloaded here (gitignored)
IMAGE_SIZE = 28             # MNIST images are 28x28
BATCH_SIZE = 64


# ------------------------------------------------------------------
# Standard MNIST loaders
# ------------------------------------------------------------------

def get_mnist_loaders(batch_size: int = BATCH_SIZE, data_dir: str = DATA_DIR):
    """
    Download (if needed) and return DataLoaders for MNIST train and test sets.

    Returns:
        train_loader: DataLoader for training data
        test_loader:  DataLoader for test/validation data
    """

    # Basic transform: convert PIL image to tensor, then normalize
    # Mean=0.1307 and Std=0.3081 are the standard MNIST statistics
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # download=True will fetch MNIST automatically on first run
    train_dataset = torchvision.datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,       # shuffle each epoch to avoid order bias
        num_workers=0       # set to 2-4 if you have multiple CPU cores
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    print(f"[data_loader] Train samples: {len(train_dataset)}")
    print(f"[data_loader] Test  samples: {len(test_dataset)}")
    return train_loader, test_loader


# ------------------------------------------------------------------
# Synthetic multi-digit image builder
# ------------------------------------------------------------------

def make_multidigit_image(digit_images: list, gap: int = 4) -> Image.Image:
    """
    Concatenate a list of 28x28 PIL images side-by-side to form
    a single multi-digit image — simulating a bank check amount.

    Args:
        digit_images: list of PIL.Image objects, each 28x28 (one digit each)
        gap:          pixel gap between adjacent digits

    Returns:
        A single PIL.Image containing all digits in a row

    Example:
        # Build the number "142" from three MNIST digit images
        img = make_multidigit_image([img_1, img_4, img_2])
    """
    if not digit_images:
        raise ValueError("digit_images list must not be empty.")

    h = IMAGE_SIZE
    total_w = len(digit_images) * IMAGE_SIZE + (len(digit_images) - 1) * gap

    # White background (pixel value 255)
    result = Image.new("L", (total_w, h), color=255)

    x_offset = 0
    for img in digit_images:
        result.paste(img, (x_offset, 0))
        x_offset += IMAGE_SIZE + gap

    return result


def amount_to_digit_images(amount: int, dataset) -> Image.Image:
    """
    Given an integer bank-check amount and an MNIST dataset, find one
    example digit image for each digit in the number and concatenate them.

    Args:
        amount:  integer, e.g. 1500
        dataset: torchvision MNIST dataset (un-transformed, for PIL images)

    Returns:
        A single PIL.Image representing the amount

    Example:
        raw_dataset = torchvision.datasets.MNIST(root="data/", train=False, download=True)
        img = amount_to_digit_images(1500, raw_dataset)
    """
    digit_chars = str(amount)   # "1500" → ['1','5','0','0']

    # Build a lookup: digit (int) → index of first matching image in dataset
    digit_to_idx = {}
    for idx, (_, label) in enumerate(dataset):
        if label not in digit_to_idx:
            digit_to_idx[label] = idx
        if len(digit_to_idx) == 10:
            break   # found one example for each digit 0-9

    digit_images = []
    for ch in digit_chars:
        d = int(ch)
        if d not in digit_to_idx:
            raise ValueError(f"Could not find a sample for digit {d} in dataset.")
        pil_img, _ = dataset[digit_to_idx[d]]  # PIL image when no transform
        digit_images.append(pil_img)

    return make_multidigit_image(digit_images)


# ------------------------------------------------------------------
# Quick sanity-check when run as a script
# ------------------------------------------------------------------

if __name__ == "__main__":
    train_loader, test_loader = get_mnist_loaders()
    images, labels = next(iter(test_loader))
    print(f"Batch shape: {images.shape}")   # should be [64, 1, 28, 28]
    print(f"Label sample: {labels[:10]}")
