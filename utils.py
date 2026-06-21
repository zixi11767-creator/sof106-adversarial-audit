# src/utils.py
#
# Shared helper functions used across train.py, attacks.py, and defenses.py.
# - Accuracy computation
# - Pretty-printing epoch summaries
# - Saving results to CSV for later analysis / plotting

import os
import csv
import time
import datetime
import torch


# ------------------------------------------------------------------
# Accuracy
# ------------------------------------------------------------------

def compute_accuracy(outputs: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Compute classification accuracy for a batch.

    Args:
        outputs: raw logits tensor of shape [batch, num_classes]
        labels:  ground-truth labels tensor of shape [batch]

    Returns:
        accuracy as a float between 0.0 and 1.0
    """
    preds = outputs.argmax(dim=1)
    correct = (preds == labels).sum().item()
    return correct / labels.size(0)


# ------------------------------------------------------------------
# Logging
# ------------------------------------------------------------------

def log_epoch(record: dict):
    """
    Print a single epoch summary line to the console.

    Args:
        record: dict with any numeric keys (e.g. epoch, train_loss, val_acc, ...)
    """
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    parts = [f"{k}={v}" for k, v in record.items()]
    print(f"[{timestamp}]  " + "  |  ".join(parts))


def log_message(msg: str):
    """Print a timestamped info message."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}")


# ------------------------------------------------------------------
# Result saving
# ------------------------------------------------------------------

def save_results_csv(records: list, filepath: str):
    """
    Save a list of dicts to a CSV file.

    Args:
        records:  list of dicts, e.g. [{"epoch": 1, "val_acc": 0.98}, ...]
        filepath: destination path (directories will be created if needed)

    The CSV header is derived from the keys of the first record.
    """
    if not records:
        print("[utils] No records to save.")
        return

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    fieldnames = list(records[0].keys())

    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"[utils] Saved {len(records)} rows → {filepath}")


def save_attack_results(model_name: str, attack_name: str,
                        defense_name: str, metrics: dict,
                        filepath: str = "results/experiment_summary.csv"):
    """
    Append one row of experiment results to the shared summary CSV.

    This is the main function to call after running each of the
    8 experiment combinations (2 models × 2 attacks × 2 defenses).

    Args:
        model_name:   e.g. "CustomCNN" or "ResNet18MNIST"
        attack_name:  e.g. "FGSM" or "PGD"
        defense_name: e.g. "None", "AdversarialTraining", "GaussianBlur", "JPEG"
        metrics:      dict with "clean_accuracy", "adv_accuracy", "attack_success_rate"
        filepath:     where to write/append the summary CSV
    """
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    row = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "attack": attack_name,
        "defense": defense_name,
        **metrics,
    }

    file_exists = os.path.isfile(filepath)

    with open(filepath, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print(f"[utils] Appended result → {filepath}")


# ------------------------------------------------------------------
# Timer context manager (handy for benchmarking)
# ------------------------------------------------------------------

class Timer:
    """
    Simple context manager to time a block of code.

    Usage:
        with Timer("Training"):
            train_one_epoch(...)
        # prints: [Timer] Training took 42.3s
    """
    def __init__(self, label: str = ""):
        self.label = label

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        elapsed = time.time() - self.start
        print(f"[Timer] {self.label} took {elapsed:.1f}s")


# ------------------------------------------------------------------
# Device helper
# ------------------------------------------------------------------

def get_device() -> torch.device:
    """Return GPU if available, otherwise CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[utils] Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[utils] No GPU found — using CPU (training will be slower)")
    return device


# ------------------------------------------------------------------
# Quick test
# ------------------------------------------------------------------

if __name__ == "__main__":
    dummy_outputs = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]])
    dummy_labels  = torch.tensor([1, 0])
    acc = compute_accuracy(dummy_outputs, dummy_labels)
    print(f"Accuracy: {acc:.2f}")   # should be 1.0

    log_epoch({"epoch": 1, "train_loss": 0.234, "val_acc": 0.978})

    sample_records = [
        {"epoch": 1, "loss": 0.5, "acc": 0.82},
        {"epoch": 2, "loss": 0.3, "acc": 0.91},
    ]
    save_results_csv(sample_records, "results/test_output.csv")

    with Timer("Demo sleep"):
        time.sleep(0.5)
