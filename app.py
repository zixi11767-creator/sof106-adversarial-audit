# app/app.py
#
# Streamlit web app for the adversarial robustness audit project.
# Run from the project root:
#   streamlit run app/app.py
#
# Three tabs:
#   Tab 1 - Upload an image and see the model's clean prediction
#   Tab 2 - Attack demo: original vs adversarial side-by-side
#   Tab 3 - Defense comparison + experiment results heatmap

import os

import streamlit as st
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw

from model import CustomCNN, ResNet18MNIST, load_model
from data_loader import IMAGE_SIZE
from experiment_controller import (
    pil_to_mnist_tensor,
    predict,
    prediction_summary,
    run_attack,
    run_experiment,
    tensor_to_display,
    uploaded_file_fingerprint,
)


# ------------------------------------------------------------------
# App-wide configuration
# ------------------------------------------------------------------

st.set_page_config(
    page_title="Adversarial Robustness Audit",
    page_icon="AI",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEFENSE_DIR = os.path.join(BASE_DIR, "defense")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# MNIST normalization constants
MNIST_MEAN = 0.1307
MNIST_STD  = 0.3081
DEFAULT_ATTACK_EPSILON = 0.3
pil_to_tensor = pil_to_mnist_tensor
# ------------------------------------------------------------------
# Helper: load model (cached so it's not reloaded on every interaction)
# ------------------------------------------------------------------

@st.cache_resource
def load_cached_model(model_name: str):
    """Load and cache the selected model. Returns None if weights not found."""
    if model_name == "CustomCNN":
        model = CustomCNN()
        path  = os.path.join(MODELS_DIR, "custom_cnn.pt")
    else:
        model = ResNet18MNIST(pretrained=False)
        path  = os.path.join(MODELS_DIR, "resnet18_mnist.pt")

    if not os.path.exists(path):
        return None, path

    model = load_model(model, path, DEVICE)
    model.eval()
    return model, path


def add_attack_setting(df: pd.DataFrame) -> pd.DataFrame:
    """Create a display column that includes defense information when present."""
    df = df.copy()

    if "Defense" not in df.columns:
        df["Defense"] = "None"

    df["Defense"] = df["Defense"].fillna("None")
    df["Attack Setting"] = np.where(
        df["Defense"].astype(str).str.lower().eq("none"),
        df["Attack"],
        df["Attack"] + " + " + df["Defense"]
    )

    return df


def load_results_table() -> pd.DataFrame:
    """Load experiment results from the main CSV and legacy defense XLSX."""
    summary_path = os.path.join(RESULTS_DIR, "experiment_summary.csv")
    defense_path = os.path.join(DEFENSE_DIR, "results.xlsx")
    frames = []

    if os.path.exists(summary_path):
        frames.append(pd.read_csv(summary_path))

    if os.path.exists(defense_path):
        try:
            defense_df = pd.read_excel(defense_path)
            if {"Model", "Attack Setting", "Accuracy (%)"}.issubset(defense_df.columns):
                defense_df = defense_df.copy()
                parsed = defense_df["Attack Setting"].str.split(" + ", n=1, regex=False)
                defense_df["Attack"] = parsed.str[0]
                defense_df["Defense"] = parsed.str[1].fillna("None")
                defense_df = defense_df[defense_df["Defense"] != "None"]
                frames.append(defense_df[["Model", "Attack", "Defense", "Accuracy (%)"]])
        except Exception:
            pass

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = combined.drop_duplicates(
        subset=["Model", "Attack", "Defense"],
        keep="first"
    )
    return add_attack_setting(combined)


def otsu_threshold(gray: np.ndarray) -> int:
    """Compute a simple Otsu threshold for a grayscale image array."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    sum_total = np.dot(np.arange(256), hist)
    sum_background = 0.0
    weight_background = 0.0
    max_variance = -1.0
    threshold = 127

    for value in range(256):
        weight_background += hist[value]
        if weight_background == 0:
            continue

        weight_foreground = total - weight_background
        if weight_foreground == 0:
            break

        sum_background += value * hist[value]
        mean_background = sum_background / weight_background
        mean_foreground = (sum_total - sum_background) / weight_foreground
        variance = weight_background * weight_foreground * (mean_background - mean_foreground) ** 2

        if variance > max_variance:
            max_variance = variance
            threshold = value

    return threshold


def merge_close_ranges(ranges, max_gap: int = 2):
    """Merge neighboring projection ranges split by tiny whitespace gaps."""
    if not ranges:
        return []

    merged = [ranges[0]]
    for start, end in ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end <= max_gap:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))

    return merged


def segment_digits(pil_img: Image.Image):
    """Segment handwritten digits using thresholding and vertical projection."""
    gray_img = pil_img.convert("L")
    gray = np.array(gray_img)
    threshold = otsu_threshold(gray)

    border = np.concatenate([
        gray[0, :],
        gray[-1, :],
        gray[:, 0],
        gray[:, -1],
    ])
    foreground_is_dark = border.mean() > 127
    mask = gray < threshold if foreground_is_dark else gray > threshold

    col_counts = mask.sum(axis=0)
    min_col_ink = max(1, int(mask.shape[0] * 0.01))
    ink_columns = np.where(col_counts > min_col_ink)[0]

    if ink_columns.size == 0:
        return [], gray_img, mask

    raw_ranges = []
    start = prev = int(ink_columns[0])
    for col in ink_columns[1:]:
        col = int(col)
        if col == prev + 1:
            prev = col
        else:
            raw_ranges.append((start, prev + 1))
            start = prev = col
    raw_ranges.append((start, prev + 1))

    x_ranges = merge_close_ranges(raw_ranges, max_gap=2)
    boxes = []
    min_area = max(8, int(mask.size * 0.0005))

    for x1, x2 in x_ranges:
        digit_mask = mask[:, x1:x2]
        rows = np.where(digit_mask.sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue

        y1 = int(rows[0])
        y2 = int(rows[-1]) + 1
        area = int(digit_mask.sum())
        width = x2 - x1
        height = y2 - y1

        if area < min_area or width < 2 or height < 4:
            continue

        pad = 2
        boxes.append((
            max(0, x1 - pad),
            max(0, y1 - pad),
            min(gray_img.width, x2 + pad),
            min(gray_img.height, y2 + pad),
        ))

    boxes.sort(key=lambda box: box[0])
    return boxes, gray_img, mask


def preprocess_digit(gray_img: Image.Image, box, mask=None):
    """Crop one digit and center it on a 28x28 white canvas for MNIST inference."""
    if mask is not None:
        x1, y1, x2, y2 = box
        digit_mask = mask[y1:y2, x1:x2]
        digit_arr = np.where(digit_mask, 0, 255).astype(np.uint8)
        digit = Image.fromarray(digit_arr, mode="L")
    else:
        digit = gray_img.crop(box)

    canvas_size = max(digit.size) + 8
    canvas = Image.new("L", (canvas_size, canvas_size), color=255)
    offset = ((canvas_size - digit.width) // 2, (canvas_size - digit.height) // 2)
    canvas.paste(digit, offset)
    return canvas.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)


def draw_digit_boxes(pil_img: Image.Image, boxes):
    """Draw detected digit boxes on top of the uploaded image."""
    boxed = pil_img.convert("RGB")
    draw = ImageDraw.Draw(boxed)

    for idx, box in enumerate(boxes, start=1):
        draw.rectangle(box, outline="red", width=3)
        draw.text((box[0], max(0, box[1] - 14)), str(idx), fill="red")

    return boxed


def preprocess_window(window: Image.Image) -> Image.Image:
    """Center a 28x28 sliding-window crop on an MNIST-style white canvas."""
    gray = window.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    arr = np.array(gray)
    threshold = otsu_threshold(arr)
    foreground_is_dark = arr.mean() > 127
    mask = arr < threshold if foreground_is_dark else arr > threshold

    if mask.sum() == 0:
        return gray

    rows = np.where(mask.sum(axis=1) > 0)[0]
    cols = np.where(mask.sum(axis=0) > 0)[0]
    if rows.size == 0 or cols.size == 0:
        return gray

    digit_arr = np.where(mask, 0, 255).astype(np.uint8)
    digit = Image.fromarray(digit_arr, mode="L").crop((
        int(cols[0]),
        int(rows[0]),
        int(cols[-1]) + 1,
        int(rows[-1]) + 1,
    ))

    scale = min(20 / max(digit.width, 1), 20 / max(digit.height, 1))
    new_size = (
        max(1, int(digit.width * scale)),
        max(1, int(digit.height * scale)),
    )
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)

    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=255)
    offset = ((IMAGE_SIZE - digit.width) // 2, (IMAGE_SIZE - digit.height) // 2)
    canvas.paste(digit, offset)
    return canvas


def merge_window_candidates(candidates, overlap_threshold: float = 0.35):
    """Keep the strongest window per digit region using simple horizontal NMS."""
    if not candidates:
        return []

    ranked = sorted(candidates, key=lambda item: item["confidence"], reverse=True)
    selected = []
    median_width = np.median([item["x2"] - item["x1"] for item in candidates])
    min_center_gap = max(12, int(median_width * 0.55))

    for candidate in ranked:
        center = (candidate["x1"] + candidate["x2"]) / 2
        too_close = False

        for kept in selected:
            kept_center = (kept["x1"] + kept["x2"]) / 2
            if abs(center - kept_center) < min_center_gap:
                too_close = True
                break

        if not too_close:
            selected.append(candidate)

    return sorted(selected, key=lambda item: item["x1"])


def sliding_window_digit_recognition(model, pil_img: Image.Image):
    """
    Recognize a multi-digit amount with projection-guided sliding windows.
    The image is split into digit regions first, then each region is classified
    by the existing MNIST model. No OCR libraries are used.
    """
    gray = pil_img.convert("L")
    target_height = 72
    if gray.height != target_height:
        new_width = max(IMAGE_SIZE, int(gray.width * target_height / max(1, gray.height)))
        gray = gray.resize((new_width, target_height), Image.Resampling.LANCZOS)

    arr = np.array(gray)
    threshold = otsu_threshold(arr)
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    foreground_is_dark = border.mean() > 127
    mask = arr < threshold if foreground_is_dark else arr > threshold

    min_row_ink = max(1, int(mask.shape[1] * 0.015))
    row_indices = np.where(mask.sum(axis=1) > min_row_ink)[0]
    if row_indices.size == 0:
        return [], gray.convert("RGB"), []

    row_ranges = []
    start = prev = int(row_indices[0])
    for row in row_indices[1:]:
        row = int(row)
        if row <= prev + 2:
            prev = row
        else:
            row_ranges.append((start, prev + 1))
            start = prev = row
    row_ranges.append((start, prev + 1))

    # Bank-check amount images should contain one amount line. If a screenshot
    # has several rows, use the row band with the most ink as the amount line.
    y1, y2 = max(
        row_ranges,
        key=lambda band: mask[band[0]:band[1], :].sum()
    )
    y1 = max(0, y1 - 3)
    y2 = min(gray.height, y2 + 4)
    line_mask = mask[y1:y2, :]

    min_col_ink = max(1, int(line_mask.shape[0] * 0.08))
    col_indices = np.where(line_mask.sum(axis=0) > min_col_ink)[0]
    if col_indices.size == 0:
        return [], gray.convert("RGB"), []

    raw_ranges = []
    start = prev = int(col_indices[0])
    max_gap = max(2, int(gray.width * 0.012))
    for col in col_indices[1:]:
        col = int(col)
        if col <= prev + max_gap:
            prev = col
        else:
            raw_ranges.append((start, prev + 1))
            start = prev = col
    raw_ranges.append((start, prev + 1))

    digit_ranges = []
    for x1, x2 in raw_ranges:
        width = x2 - x1
        if width < 3:
            continue

        # Split very wide regions at low-ink valleys so "1500" cannot collapse
        # into a single detection when digits are close together.
        if width > line_mask.shape[0] * 1.35:
            projection = line_mask[:, x1:x2].sum(axis=0)
            valley_threshold = max(1, int(line_mask.shape[0] * 0.06))
            valley_cols = np.where(projection <= valley_threshold)[0]
            split_points = []
            if valley_cols.size:
                groups = []
                s = p = int(valley_cols[0])
                for v in valley_cols[1:]:
                    v = int(v)
                    if v <= p + 1:
                        p = v
                    else:
                        groups.append((s, p))
                        s = p = v
                groups.append((s, p))
                for s, p in groups:
                    split_points.append(x1 + (s + p) // 2)

            last = x1
            for split in split_points:
                if split - last >= 4:
                    digit_ranges.append((last, split))
                    last = split
            if x2 - last >= 4:
                digit_ranges.append((last, x2))
        else:
            digit_ranges.append((x1, x2))

    candidates = []
    detections = []
    for x1, x2 in digit_ranges:
        local = line_mask[:, x1:x2]
        rows = np.where(local.sum(axis=1) > 0)[0]
        if rows.size == 0:
            continue

        box_y1 = max(0, y1 + int(rows[0]) - 3)
        box_y2 = min(gray.height, y1 + int(rows[-1]) + 4)
        box_x1 = max(0, x1 - 3)
        box_x2 = min(gray.width, x2 + 3)

        best = None
        for pad in (0, 3, 6):
            crop_box = (
                max(0, box_x1 - pad),
                max(0, box_y1 - pad),
                min(gray.width, box_x2 + pad),
                min(gray.height, box_y2 + pad),
            )
            crop = gray.crop(crop_box)
            processed = preprocess_window(crop)
            tensor = pil_to_tensor(processed)
            pred, conf, _ = predict(model, tensor)
            candidate = {
                "digit": str(pred),
                "confidence": conf,
                "crop": processed,
                "x1": crop_box[0],
                "x2": crop_box[2],
                "y1": crop_box[1],
                "y2": crop_box[3],
                "box": crop_box,
            }
            candidates.append(candidate)
            if best is None or conf > best["confidence"]:
                best = candidate

        if best is not None:
            detections.append(best)

    detections = sorted(detections, key=lambda item: item["x1"])
    boxed = gray.convert("RGB")
    draw = ImageDraw.Draw(boxed)

    for idx, detection in enumerate(detections, start=1):
        draw.rectangle(detection["box"], outline="red", width=2)
        label = f"{detection['digit']} {detection['confidence']*100:.0f}%"
        draw.text((detection["x1"], max(0, detection["y1"] - 12)), label, fill="red")

    return detections, boxed, candidates


def make_tensor_strip(tensors, gap: int = 8) -> Image.Image:
    """Render a list of normalized digit tensors as one horizontal strip."""
    if not tensors:
        return Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=0)

    images = [Image.fromarray(tensor_to_display(tensor)) for tensor in tensors]
    width = len(images) * IMAGE_SIZE + (len(images) - 1) * gap
    strip = Image.new("L", (width, IMAGE_SIZE), color=0)
    x = 0
    for image in images:
        strip.paste(image, (x, 0))
        x += IMAGE_SIZE + gap
    return strip


def evaluate_multidigit_robustness(model, detections, attack_name, defense_name):
    """Run amount-level attack/defense evaluation over detected digit crops."""
    epsilons = [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06,
        0.08, 0.10, 0.12, 0.15, 0.18, 0.21,
        0.24, 0.27, 0.30,
    ]
    attempts = []
    best = None
    best_score = (-1, -1, 0.0)

    for epsilon in epsilons:
        digit_results = []

        for detection in detections:
            pipeline = run_experiment(
                model,
                detection["crop"],
                attack_name,
                defense_name,
                epsilon,
            )
            evaluation = pipeline["evaluation"]
            digit_results.append({
                "pipeline": pipeline,
                "clean_digit": str(evaluation["clean"]["prediction"]),
                "attack_digit": str(evaluation["adversarial"]["prediction"]),
                "defense_digit": str(evaluation["defended"]["prediction"]),
                "clean_conf": evaluation["clean"]["confidence"],
                "attack_conf": evaluation["adversarial"]["confidence"],
                "defense_conf": evaluation["defended"]["confidence"],
            })

        clean_amount = "".join(item["clean_digit"] for item in digit_results)
        attacked_amount = "".join(item["attack_digit"] for item in digit_results)
        defended_amount = "".join(item["defense_digit"] for item in digit_results)

        attack_matches = sum(
            item["attack_digit"] == item["clean_digit"] for item in digit_results
        )
        defense_matches = sum(
            item["defense_digit"] == item["clean_digit"] for item in digit_results
        )
        restored_digits = defense_matches - attack_matches
        attack_success = attacked_amount != clean_amount
        defense_success = attack_success and defended_amount == clean_amount
        partial = attack_success and not defense_success and restored_digits > 0

        if defense_success:
            result = "SUCCESS"
            priority = 3
        elif partial:
            result = "PARTIAL"
            priority = 2
        elif attack_success:
            result = "ATTACK ONLY"
            priority = 1
        else:
            result = "NO ATTACK"
            priority = 0

        attempt = {
            "epsilon": epsilon,
            "result": result,
            "clean_amount": clean_amount,
            "attacked_amount": attacked_amount,
            "defended_amount": defended_amount,
            "attack_success": attack_success,
            "defense_success": defense_success,
            "restored_digits": restored_digits,
            "digit_results": digit_results,
        }
        attempts.append(attempt)

        # Prefer full success, then partial recovery, then any successful attack.
        # Within the same quality level, prefer the smaller critical epsilon.
        score = (priority, restored_digits, -epsilon)
        if score > best_score:
            best = attempt
            best_score = score

    return best, attempts


# ------------------------------------------------------------------
# App header
# ------------------------------------------------------------------

st.title("Adversarial Robustness Audit")
st.markdown("""
### Project Overview

This project evaluates the robustness of deep learning models
against adversarial attacks.

### Models
- CustomCNN
- ResNet18

### Attacks
- FGSM
- PGD

### Defenses
- Gaussian Blur
- JPEG Compression
""")
st.caption("SOF106 Principles of AI - Bank Check Recognition System")

# Sidebar: model selector
st.sidebar.header("Model")
available_models = ["CustomCNN"]
if os.path.exists(os.path.join(MODELS_DIR, "resnet18_mnist.pt")):
    available_models.append("ResNet18MNIST")

model_choice = st.sidebar.selectbox(
    "Select model",
    available_models,
    help="Cloud-light deployment uses CustomCNN unless ResNet18 weights are included."
)

model, model_path = load_cached_model(model_choice)

if model is None:
    st.sidebar.warning(
        f"Weights not found at `{model_path}`.\n\n"
        "Run `python train.py --model cnn` (or `--model resnet`) first, "
        "then share the `.pt` file via Google Drive."
    )


# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Tab 1 - Clean Prediction",
    "Tab 2 - Attack Demo",
    "Tab 3 - Defense Comparison",
    "Tab 4 - Bank Check Demo",
    "Tab 5 - Multi-Digit Robustness"
])


# =====================================================================
# TAB 1: Upload image -> clean prediction
# =====================================================================

with tab1:

    st.header("Clean Prediction")

    st.write(
        "Upload a handwritten digit image (PNG/JPG) "
        "to see how the model classifies it."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["png", "jpg", "jpeg"],
        key="tab1_upload"
    )

    if uploaded_file is not None:

        pil_img = Image.open(uploaded_file).convert("L")
        tensor = pil_to_tensor(pil_img)

        col_img, col_result = st.columns([1, 2])

        with col_img:
            st.image(
                pil_img,
                caption="Uploaded image (resized to 28x28)",
                width=150
            )

        with col_result:

            if model is None:
                st.error("Model not loaded -see sidebar.")

            else:

                pred, conf, probs = predict(model, tensor)

                st.metric("Predicted digit", pred)
                st.metric("Confidence", f"{conf * 100:.1f}%")

                top3_idx = np.argsort(probs)[-3:][::-1]

                st.subheader("Top-3 Predictions")

                for rank, idx in enumerate(top3_idx, start=1):
                    st.write(
                        f"{rank}. Digit {idx} -{probs[idx] * 100:.2f}%"
                    )

                fig, ax = plt.subplots(figsize=(5, 2.5))

                ax.bar(range(10), probs)

                ax.set_xticks(range(10))
                ax.set_xlabel("Digit")
                ax.set_ylabel("Probability")
                ax.set_title("Class Probability Distribution")

                st.pyplot(fig)

                plt.close(fig)

    else:
        st.info("Upload an image above to get started.")




# =====================================================================
# TAB 2: Attack demo - original vs adversarial side-by-side
# =====================================================================

with tab2:
    st.header("Attack Demo")
    st.write(
        "Upload a digit image, choose an attack, and see how it changes "
        "the image -and fools the model."
    )

    col_settings, col_display = st.columns([1, 2])

    with col_settings:
        uploaded_adv = st.file_uploader(
            "Choose an image to attack",
            type=["png", "jpg", "jpeg"],
            key="tab2_upload"
        )
        attack_choice = st.radio(
            "Attack method",
            ["FGSM", "PGD"],
            help="FGSM: fast one-step | PGD: stronger multi-step"
        )
        epsilon = st.slider(
            "Epsilon (perturbation budget)",
            min_value=0.01, max_value=0.5, value=0.3, step=0.01,
            help="Larger epsilon = more perturbation = stronger attack"
        )
        run_attack_clicked = st.button("Run Attack", type="primary")

    with col_display:
        if uploaded_adv and run_attack_clicked:
            if model is None:
                st.error("Model not loaded -see sidebar.")
            else:
                pil_img = Image.open(uploaded_adv).convert("L")
                tensor  = pil_to_tensor(pil_img).to(DEVICE)

                adv_tensor = run_attack(model, tensor, attack_choice, epsilon)

                # Predictions
                orig_eval = prediction_summary(model, tensor)
                adv_eval = prediction_summary(model, adv_tensor)
                orig_pred = orig_eval["prediction"]
                orig_conf = orig_eval["confidence"]
                adv_pred = adv_eval["prediction"]
                adv_conf = adv_eval["confidence"]

                # Display
                orig_img = tensor_to_display(tensor)
                adv_img  = tensor_to_display(adv_tensor)
                diff_img = np.abs(orig_img.astype(int) - adv_img.astype(int)).astype(np.uint8)

                c1, c2, c3 = st.columns(3)
                c1.image(orig_img, caption=f"Original\nPred: {orig_pred} ({orig_conf*100:.1f}%)",
                         width=140, clamp=True)
                c2.image(adv_img,  caption=f"Adversarial\nPred: {adv_pred} ({adv_conf*100:.1f}%)",
                         width=140, clamp=True)
                c3.image(diff_img * 10, caption="Perturbation x10", width=140, clamp=True)

                if orig_pred != adv_pred:
                    st.success(f"Attack succeeded! Model changed prediction: "
                               f"{orig_pred} -> {adv_pred}")
                else:
                    st.info(f"Attack failed -model still predicts {orig_pred}. "
                            "Try increasing epsilon or switching to PGD.")
        else:
            st.info("Upload an image and click **Run Attack** to see the result.")


# =====================================================================
# TAB 3: Defense comparison + experiment heatmap
# =====================================================================

with tab3:
    st.header("Defense Comparison & Experiment Results")

    st.subheader("Run a Defense")
    st.write(
        "Upload a digit image, apply an attack, then apply a defense "
        "and compare the model's accuracy."
    )

    col_def_settings, col_def_display = st.columns([1, 2])

    with col_def_settings:
        uploaded_def = st.file_uploader(
            "Choose an image",
            type=["png", "jpg", "jpeg"],
            key="tab3_upload"
        )

        attack_def = st.radio(
            "Attack",
            ["FGSM", "PGD"],
            key="tab3_attack"
        )

        defense_def = st.radio(
            "Defense",
            ["None", "Gaussian Blur", "JPEG Compression", "Median Filter + JPEG"],
            key="tab3_defense"
        )

        run_defense_clicked = st.button(
            "Run Robustness Evaluation",
            type="primary",
            key="tab3_compare"
        )

        st.info(
            "The graded evaluation runs Low, Medium, and High attack strengths "
            "with the same uploaded image and selected defense. It also scans "
            "for a Critical(auto) epsilon where the attack first becomes useful."
        )

    with col_def_display:
        if uploaded_def is not None and run_defense_clicked:
            if model is None:
                st.error("Model not loaded -see sidebar.")
            else:
                file_key = uploaded_file_fingerprint(uploaded_def)
                pipeline_key = (
                    file_key,
                    model_choice,
                    attack_def,
                    defense_def,
                    "graded_v1",
                )

                if st.session_state.get("tab3_pipeline_key") != pipeline_key:
                    uploaded_def.seek(0)
                    tab3_image = Image.open(uploaded_def).convert("L")
                    attack_levels = [
                        ("Low", 0.03),
                        ("Medium", 0.06),
                        ("High", 0.12),
                    ]
                    graded_results = []

                    for level_name, epsilon_value in attack_levels:
                        pipeline = run_experiment(
                            model,
                            tab3_image,
                            attack_def,
                            defense_def,
                            epsilon_value,
                        )
                        evaluation = pipeline["evaluation"]
                        metrics = pipeline["metrics"]
                        clean_eval = evaluation["clean"]
                        adv_eval = evaluation["adversarial"]
                        def_eval = evaluation["defended"]
                        attack_effective = clean_eval["prediction"] != adv_eval["prediction"]
                        recovered = def_eval["prediction"] == clean_eval["prediction"]
                        improved = evaluation["attacked_class_confidence_change"] < 0

                        if not attack_effective:
                            result_label = "NO ATTACK"
                        elif recovered:
                            result_label = "SUCCESS"
                        elif improved:
                            result_label = "PARTIAL"
                        else:
                            result_label = "FAIL"

                        graded_results.append({
                            "level": level_name,
                            "epsilon": epsilon_value,
                            "pipeline": pipeline,
                            "row": {
                                "Attack Level": level_name,
                                "Epsilon": epsilon_value,
                                "Attack Effective": "Yes" if attack_effective else "No",
                                "Clean Prediction": clean_eval["prediction"],
                                "Attack Prediction": adv_eval["prediction"],
                                "Defense Prediction": def_eval["prediction"],
                                "Clean Confidence": f"{clean_eval['confidence']*100:.1f}%",
                                "Attack Confidence": f"{adv_eval['confidence']*100:.1f}%",
                                "Defense Confidence": f"{def_eval['confidence']*100:.1f}%",
                                "Confidence Drop": f"{metrics['confidence_drop']*100:.1f}%",
                                "Result": result_label,
                                "Reason": evaluation["reason"],
                            },
                        })

                    critical_candidates = []
                    critical_epsilons = [
                        0.01, 0.02, 0.03, 0.04, 0.05, 0.06,
                        0.08, 0.10, 0.12, 0.15, 0.18, 0.21,
                        0.24, 0.27, 0.30,
                    ]
                    for epsilon_value in critical_epsilons:
                        pipeline = run_experiment(
                            model,
                            tab3_image,
                            attack_def,
                            defense_def,
                            float(epsilon_value),
                        )
                        evaluation = pipeline["evaluation"]
                        clean_eval = evaluation["clean"]
                        adv_eval = evaluation["adversarial"]
                        def_eval = evaluation["defended"]
                        attack_effective = clean_eval["prediction"] != adv_eval["prediction"]

                        if not attack_effective:
                            continue

                        recovered = def_eval["prediction"] == clean_eval["prediction"]
                        improved = evaluation["attacked_class_confidence_change"] < 0
                        if recovered:
                            priority = 3
                            result_label = "SUCCESS"
                        elif improved:
                            priority = 2
                            result_label = "PARTIAL"
                        else:
                            priority = 1
                            result_label = "FAIL"

                        critical_candidates.append({
                            "priority": priority,
                            "epsilon": float(epsilon_value),
                            "result": result_label,
                            "pipeline": pipeline,
                        })

                    if critical_candidates:
                        best_critical = sorted(
                            critical_candidates,
                            key=lambda item: (-item["priority"], item["epsilon"])
                        )[0]
                        pipeline = best_critical["pipeline"]
                        evaluation = pipeline["evaluation"]
                        metrics = pipeline["metrics"]
                        clean_eval = evaluation["clean"]
                        adv_eval = evaluation["adversarial"]
                        def_eval = evaluation["defended"]

                        graded_results.append({
                            "level": "Critical(auto)",
                            "epsilon": best_critical["epsilon"],
                            "pipeline": pipeline,
                            "row": {
                                "Attack Level": "Critical(auto)",
                                "Epsilon": best_critical["epsilon"],
                                "Attack Effective": "Yes",
                                "Clean Prediction": clean_eval["prediction"],
                                "Attack Prediction": adv_eval["prediction"],
                                "Defense Prediction": def_eval["prediction"],
                                "Clean Confidence": f"{clean_eval['confidence']*100:.1f}%",
                                "Attack Confidence": f"{adv_eval['confidence']*100:.1f}%",
                                "Defense Confidence": f"{def_eval['confidence']*100:.1f}%",
                                "Confidence Drop": f"{metrics['confidence_drop']*100:.1f}%",
                                "Result": best_critical["result"],
                                "Reason": evaluation["reason"],
                            },
                        })

                    st.session_state["tab3_pipeline_key"] = pipeline_key
                    st.session_state["tab3_graded_results"] = graded_results
                else:
                    graded_results = st.session_state["tab3_graded_results"]

                display_pipeline = graded_results[-1]["pipeline"]
                display_eval = display_pipeline["evaluation"]
                clean_eval = display_eval["clean"]
                adv_eval = display_eval["adversarial"]
                def_eval = display_eval["defended"]
                c1, c2, c3 = st.columns(3)

                c1.image(
                    tensor_to_display(display_pipeline["clean_image"]),
                    caption="Clean image",
                    width=120,
                    clamp=True
                )
                c2.image(
                    tensor_to_display(display_pipeline["adversarial_image"]),
                    caption="After high attack",
                    width=120,
                    clamp=True
                )
                c3.image(
                    tensor_to_display(display_pipeline["defended_image"]),
                    caption="After high defense",
                    width=120,
                    clamp=True
                )

                c1.metric(
                    "Clean prediction",
                    f"Digit {clean_eval['prediction']}",
                    f"{clean_eval['confidence']*100:.1f}%"
                )
                c2.metric(
                    "After attack",
                    f"Digit {adv_eval['prediction']}",
                    f"{adv_eval['confidence']*100:.1f}%"
                )
                c3.metric(
                    "After defense",
                    f"Digit {def_eval['prediction']}",
                    f"{def_eval['confidence']*100:.1f}%"
                )
                c3.caption(
                    f"Confidence change vs attack: "
                    f"{display_eval['confidence_change']*100:+.1f}%"
                )

                st.write(
                    "Prediction path: "
                    f"{clean_eval['prediction']} -> "
                    f"{adv_eval['prediction']} -> "
                    f"{def_eval['prediction']}"
                )

                st.subheader("Graded Robustness Results")
                results_table = pd.DataFrame([item["row"] for item in graded_results])
                st.dataframe(results_table, use_container_width=True, hide_index=True)

                result_counts = results_table["Result"].value_counts().to_dict()
                st.write(
                    "Summary: "
                    f"SUCCESS={result_counts.get('SUCCESS', 0)}, "
                    f"PARTIAL={result_counts.get('PARTIAL', 0)}, "
                    f"FAIL={result_counts.get('FAIL', 0)}, "
                    f"NO ATTACK={result_counts.get('NO ATTACK', 0)}"
                )
        else:
            st.info("Upload an image above and click Run Robustness Evaluation.")

    # ------------------------------------------------------------------
    # Experiment results heatmap
    # ------------------------------------------------------------------
    # ===================================
    # Experiment Results
    # ===================================

    st.markdown("---")

    st.subheader("Experiment Results Heatmap")

    st.write(
        "This heatmap summarises model accuracy under different "
        "adversarial attack scenarios."
    )

    df = load_results_table()

    if not df.empty:

        with st.expander("View Raw Results Table"):
            st.dataframe(df, use_container_width=True)

        try:

            pivot = df.pivot_table(
                index="Model",
                columns="Attack Setting",
                values="Accuracy (%)",
                aggfunc="mean"
            )

            fig, ax = plt.subplots(figsize=(8, 4))

            sns.heatmap(
                pivot,
                annot=True,
                fmt=".2f",
                linewidths=1,
                linecolor="white",
                cmap="RdYlGn",
                ax=ax
            )

            ax.set_title(
                "Model Accuracy Under Different Attacks",
                fontsize=14,
                pad=12
            )

            ax.set_xlabel("Attack / Defense Setting")
            ax.set_ylabel("Model")

            st.pyplot(fig)

            plt.close(fig)

        except Exception as e:
            st.warning(
                f"Could not render heatmap: {e}"
            )

    else:

        st.warning(
            "Experiment summary file not found."
        )

    # ===================================
    # Key Findings
    # ===================================

    st.subheader("Key Findings")

    st.success(
        """
-Both models achieved over 98% accuracy on clean MNIST images.

-FGSM significantly reduced model accuracy.

-PGD was the strongest adversarial attack.

-Input preprocessing defenses partially improved robustness.

-ResNet18 and CustomCNN showed different levels of attack resistance.
"""
    )

    # ===================================
    # Footer
    # ===================================

    st.markdown("---")

    st.caption(
        "SOF106 Adversarial Robustness Audit | "
        "Models: CustomCNN + ResNet18 | "
        "Attacks: FGSM + PGD | "
        "Defenses: Gaussian Blur + JPEG Compression"
    )


# =====================================================
# TAB 4 : Bank Check Recognition Demo
# =====================================================

with tab4:

    st.header("Bank Check Recognition Demo")

    st.write(
        "Upload a bank-check amount image containing multiple handwritten digits."
    )

    uploaded_check = st.file_uploader(
        "Upload check amount image",
        type=["png", "jpg", "jpeg"],
        key="tab4_upload"
    )

    if uploaded_check is None:

        st.info("Upload an image such as 100.png, 250.png, 1500.png, or 9876.png.")

    elif model is None:

        st.error("Model not loaded.")

    else:

        pil_img = Image.open(uploaded_check).convert("RGB")
        detections, boxed_img, window_candidates = sliding_window_digit_recognition(
            model,
            pil_img,
        )

        if not detections:

            st.warning(
                "No high-confidence digit windows were detected. Try a clearer image with separated dark digits on a light background."
            )

        else:

            predicted_digits = [item["digit"] for item in detections]
            digit_confidences = [item["confidence"] for item in detections]
            recognized_amount = "".join(predicted_digits)

            col_img, col_result = st.columns([1, 2])

            with col_img:

                st.image(
                    boxed_img,
                    caption="Sliding-window digit detections",
                    use_container_width=True
                )

            with col_result:

                st.metric(
                    "Detected Digits",
                    len(detections)
                )

                st.metric(
                    "Predicted Digits",
                    " ".join(predicted_digits)
                )

                st.metric(
                    "Recognized Amount",
                    f"${recognized_amount}"
                )

            st.subheader("Individual Digit Predictions")

            result_rows = []
            digit_columns = st.columns(min(len(detections), 6))
            for idx, detection in enumerate(detections):
                result_rows.append({
                    "Position": idx + 1,
                    "Digit": detection["digit"],
                    "Confidence": f"{detection['confidence'] * 100:.1f}%",
                    "Window": f"{detection['x1']}:{detection['x2']}",
                })
                with digit_columns[idx % len(digit_columns)]:
                    st.image(
                        detection["crop"],
                        caption=(
                            f"Digit {idx + 1}: {detection['digit']} "
                            f"({detection['confidence'] * 100:.1f}%)"
                        ),
                        width=90
                    )

            st.dataframe(
                pd.DataFrame(result_rows),
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# TAB 5 : Multi-Digit Robustness Demo
# =====================================================

with tab5:

    st.header("Multi-Digit Robustness Demo")

    st.write(
        "Upload a multi-digit amount image. The app detects each digit, "
        "attacks every digit crop, applies the selected defense, and compares "
        "the reconstructed amount."
    )

    col_settings, col_output = st.columns([1, 2])

    with col_settings:
        uploaded_multi = st.file_uploader(
            "Upload multi-digit amount image",
            type=["png", "jpg", "jpeg"],
            key="tab5_upload"
        )

        tab5_attack = st.radio(
            "Attack",
            ["FGSM", "PGD"],
            key="tab5_attack"
        )

        tab5_defense = st.radio(
            "Defense",
            ["Median Filter + JPEG", "Gaussian Blur", "JPEG Compression"],
            key="tab5_defense"
        )

        run_tab5 = st.button(
            "Run Multi-Digit Robustness",
            type="primary",
            key="tab5_run"
        )

        st.info(
            "The demo searches several epsilon values and selects the best "
            "amount-level case: defense success first, partial recovery second, "
            "attack-only third."
        )

    with col_output:
        if uploaded_multi is None or not run_tab5:
            st.info("Upload a clean single-line amount image and run the evaluation.")

        elif model is None:
            st.error("Model not loaded.")

        else:
            pil_img = Image.open(uploaded_multi).convert("RGB")
            detections, boxed_img, _ = sliding_window_digit_recognition(model, pil_img)

            if not detections:
                st.warning(
                    "No digits were detected. Use a clean single-line image such as "
                    "amount_100.png, amount_250.png, amount_1500.png, or amount_9876.png."
                )

            else:
                cache_key = (
                    uploaded_file_fingerprint(uploaded_multi),
                    model_choice,
                    tab5_attack,
                    tab5_defense,
                    "tab5_v1",
                )

                if st.session_state.get("tab5_key") != cache_key:
                    best, attempts = evaluate_multidigit_robustness(
                        model,
                        detections,
                        tab5_attack,
                        tab5_defense,
                    )
                    st.session_state["tab5_key"] = cache_key
                    st.session_state["tab5_best"] = best
                    st.session_state["tab5_attempts"] = attempts
                    st.session_state["tab5_boxed"] = boxed_img
                else:
                    best = st.session_state["tab5_best"]
                    attempts = st.session_state["tab5_attempts"]
                    boxed_img = st.session_state["tab5_boxed"]

                st.image(
                    boxed_img,
                    caption="Detected digit regions",
                    use_container_width=True
                )

                clean_tensors = [
                    item["pipeline"]["clean_image"] for item in best["digit_results"]
                ]
                attack_tensors = [
                    item["pipeline"]["adversarial_image"] for item in best["digit_results"]
                ]
                defense_tensors = [
                    item["pipeline"]["defended_image"] for item in best["digit_results"]
                ]

                c1, c2, c3 = st.columns(3)
                c1.image(
                    make_tensor_strip(clean_tensors),
                    caption=f"Clean: ${best['clean_amount']}",
                    width=220
                )
                c2.image(
                    make_tensor_strip(attack_tensors),
                    caption=f"Attacked: ${best['attacked_amount']}",
                    width=220
                )
                c3.image(
                    make_tensor_strip(defense_tensors),
                    caption=f"Defended: ${best['defended_amount']}",
                    width=220
                )

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Selected Epsilon", f"{best['epsilon']:.2f}")
                m2.metric("Clean Amount", f"${best['clean_amount']}")
                m3.metric("Attacked Amount", f"${best['attacked_amount']}")
                m4.metric("Defended Amount", f"${best['defended_amount']}")

                if best["result"] == "SUCCESS":
                    st.success(
                        "Amount-level Defense Success: attack changed the amount "
                        "and defense restored it."
                    )
                elif best["result"] == "PARTIAL":
                    st.warning(
                        "Partial Recovery: attack changed the amount and defense "
                        "restored at least one digit."
                    )
                elif best["result"] == "ATTACK ONLY":
                    st.error(
                        "Attack succeeded, but the selected defense did not recover "
                        "the amount."
                    )
                else:
                    st.info(
                        "No tested epsilon changed the reconstructed amount. Try PGD "
                        "or a different sample image."
                    )

                digit_rows = []
                for idx, item in enumerate(best["digit_results"], start=1):
                    digit_rows.append({
                        "Position": idx,
                        "Clean": item["clean_digit"],
                        "Attack": item["attack_digit"],
                        "Defense": item["defense_digit"],
                        "Clean Confidence": f"{item['clean_conf'] * 100:.1f}%",
                        "Attack Confidence": f"{item['attack_conf'] * 100:.1f}%",
                        "Defense Confidence": f"{item['defense_conf'] * 100:.1f}%",
                    })

                st.subheader("Digit-Level Results")
                st.dataframe(
                    pd.DataFrame(digit_rows),
                    use_container_width=True,
                    hide_index=True
                )

                attempt_rows = []
                for attempt in attempts:
                    attempt_rows.append({
                        "Epsilon": attempt["epsilon"],
                        "Result": attempt["result"],
                        "Clean Amount": attempt["clean_amount"],
                        "Attacked Amount": attempt["attacked_amount"],
                        "Defended Amount": attempt["defended_amount"],
                        "Restored Digits": attempt["restored_digits"],
                    })

                with st.expander("View epsilon search table"):
                    st.dataframe(
                        pd.DataFrame(attempt_rows),
                        use_container_width=True,
                        hide_index=True
                    )
