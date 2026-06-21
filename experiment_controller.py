# experiment_controller.py
#
# Unified experiment pipeline for single-image robustness demos.
# The controller owns preprocessing, attack, defense, prediction, and metrics so
# Streamlit tabs do not duplicate research logic.

import hashlib
from typing import Any, Dict, Optional

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps

from attacks import fgsm_attack, pgd_attack
from defenses import denormalize_mnist, preprocess_defense


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
IMAGE_SIZE = 28
DEFAULT_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pil_to_mnist_tensor(
    pil_img: Image.Image,
    device: Optional[torch.device] = None,
    invert: bool = True,
) -> torch.Tensor:
    """
    Convert a PIL image into the canonical model input:
    PIL -> grayscale -> optional invert -> Tensor [0,1] -> MNIST normalize.
    """
    image = pil_img.convert("L")
    if invert:
        image = ImageOps.invert(image)

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])

    tensor = transform(image).unsqueeze(0)
    return tensor.to(device or DEFAULT_DEVICE)


def tensor_to_display(tensor: torch.Tensor) -> np.ndarray:
    """Convert normalized MNIST tensor back to displayable uint8 pixels."""
    pixel_tensor = denormalize_mnist(tensor.detach().cpu()).squeeze()
    return (pixel_tensor.numpy().clip(0, 1) * 255).astype(np.uint8)


def uploaded_file_fingerprint(uploaded_file: Any) -> str:
    """Create a stable key for uploaded-file based experiment caching."""
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def predict(model, tensor: torch.Tensor) -> tuple[int, float, np.ndarray]:
    """Run model inference and return class, confidence, and probabilities."""
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(tensor.to(device))
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(probs.argmax().item())
        conf = float(probs[pred].item())

    return pred, conf, probs.detach().cpu().numpy()


def prediction_summary(model, tensor: torch.Tensor) -> Dict[str, Any]:
    """Return a structured prediction summary for one image tensor."""
    pred, conf, probs = predict(model, tensor)
    return {
        "prediction": pred,
        "confidence": conf,
        "probabilities": probs,
    }


def run_attack(model, image: torch.Tensor, attack_name: str, epsilon: float) -> torch.Tensor:
    """Generate an adversarial image from a normalized MNIST tensor."""
    device = next(model.parameters()).device
    image = image.to(device)

    with torch.no_grad():
        label_tensor = model(image).argmax(dim=1)

    if attack_name == "FGSM":
        attack = fgsm_attack(model, epsilon=epsilon)
    elif attack_name == "PGD":
        attack = pgd_attack(model, epsilon=epsilon)
    else:
        raise ValueError(f"Unknown attack: {attack_name}")

    return attack(image, label_tensor).detach()


def run_defense(image: torch.Tensor, defense_name: str) -> torch.Tensor:
    """Apply one preprocessing defense to a normalized adversarial tensor."""
    if defense_name == "None":
        return image.detach().clone()

    method_map = {
        "Gaussian Blur": "blur",
        "JPEG Compression": "jpeg",
        "Median Filter + JPEG": "median_jpeg",
        "blur": "blur",
        "jpeg": "jpeg",
        "median_jpeg": "median_jpeg",
    }

    if defense_name not in method_map:
        raise ValueError(f"Unknown defense: {defense_name}")

    return preprocess_defense(image, method=method_map[defense_name]).detach()


def compute_metrics(
    clean_eval: Dict[str, Any],
    adv_eval: Dict[str, Any],
    defended_eval: Dict[str, Any],
    reference_label: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute single-image metrics using a reference label.

    For uploaded demo images there is no ground-truth label, so the clean
    prediction is used as the reference. Batch scripts can pass real labels.
    """
    label = clean_eval["prediction"] if reference_label is None else int(reference_label)

    clean_correct = clean_eval["prediction"] == label
    adv_correct = adv_eval["prediction"] == label
    defense_correct = defended_eval["prediction"] == label

    attack_success = clean_correct and not adv_correct
    confidence_drop = clean_eval["confidence"] - adv_eval["confidence"]

    return {
        "clean_accuracy": 100.0 if clean_correct else 0.0,
        "adversarial_accuracy": 100.0 if adv_correct else 0.0,
        "defense_accuracy": 100.0 if defense_correct else 0.0,
        "attack_success_rate": 100.0 if attack_success else 0.0,
        "confidence_drop": float(confidence_drop),
    }


def evaluate_triplet(
    model,
    clean_image: torch.Tensor,
    adversarial_image: torch.Tensor,
    defended_image: torch.Tensor,
    reference_label: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate clean/adversarial/defended tensors with consistent criteria."""
    clean_eval = prediction_summary(model, clean_image)
    adv_eval = prediction_summary(model, adversarial_image)
    defended_eval = prediction_summary(model, defended_image)
    metrics = compute_metrics(clean_eval, adv_eval, defended_eval, reference_label)

    attacked_class = adv_eval["prediction"]
    adv_class_conf = float(adv_eval["probabilities"][attacked_class])
    defended_attacked_class_conf = float(defended_eval["probabilities"][attacked_class])
    attacked_class_confidence_change = defended_attacked_class_conf - adv_class_conf
    confidence_change = defended_eval["confidence"] - adv_eval["confidence"]

    if defended_eval["prediction"] == clean_eval["prediction"]:
        status = "success"
        reason = f"Defense recovered the clean prediction {clean_eval['prediction']}."
    elif attacked_class_confidence_change < 0:
        status = "partial"
        reason = (
            "Defense did not recover the clean prediction, but reduced "
            f"confidence in the attacked class {attacked_class}."
        )
    else:
        status = "failed"
        reason = (
            "Defense did not recover the clean prediction or reduce the "
            "adversarial effect."
        )

    return {
        "clean": clean_eval,
        "adversarial": adv_eval,
        "defended": defended_eval,
        "metrics": metrics,
        "attack_changed": clean_eval["prediction"] != adv_eval["prediction"],
        "confidence_change": float(confidence_change),
        "attacked_class_confidence_change": float(attacked_class_confidence_change),
        "status": status,
        "reason": reason,
    }


def preprocess_input_image(image: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    """Accept PIL image or already-normalized tensor and return normalized tensor."""
    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor.to(device or DEFAULT_DEVICE)

    if isinstance(image, Image.Image):
        return pil_to_mnist_tensor(image, device=device)

    raise TypeError("image must be a PIL.Image.Image or torch.Tensor")


def run_experiment(
    model,
    image: Any,
    attack_name: str,
    defense_name: str,
    epsilon: float,
    reference_label: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run the complete robustness experiment:
    preprocess -> clean prediction -> attack -> defense -> evaluation.
    """
    device = next(model.parameters()).device
    clean_image = preprocess_input_image(image, device=device)
    adversarial_image = run_attack(model, clean_image, attack_name, epsilon)
    defended_image = run_defense(adversarial_image, defense_name)
    evaluation = evaluate_triplet(
        model,
        clean_image,
        adversarial_image,
        defended_image,
        reference_label=reference_label,
    )

    return {
        "clean_image": clean_image.detach(),
        "adversarial_image": adversarial_image.detach(),
        "defended_image": defended_image.detach(),
        "evaluation": evaluation,
        "metrics": evaluation["metrics"],
        "pipeline": "PIL -> Tensor -> Normalize -> Model -> Inverse Normalize",
    }
