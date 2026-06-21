# Data & UI Report Notes

Use this as the basis for the Data & UI section of the final report.

## Role

My role was Data & UI Engineer.

I was responsible for:

- Preparing the MNIST-based data pipeline.
- Supporting synthetic multi-digit bank check amount images.
- Creating Streamlit tabs for prediction, attack demo, defense comparison, bank check recognition, and multi-digit robustness.
- Integrating model, attack, defense, and evaluation logic into a usable demo.
- Preparing demo images and check-style templates.

## Data Pipeline

The system uses MNIST handwritten digit images to simulate handwritten digits on bank checks.

The input pipeline converts uploaded images into the same format expected by the trained MNIST models:

```text
PIL image -> grayscale -> 28x28 tensor -> MNIST normalization -> model prediction
```

For display, tensors are converted back using inverse MNIST normalization.

## UI Structure

The Streamlit app contains five tabs:

- Tab 1: Clean Prediction
- Tab 2: Attack Demo
- Tab 3: Defense Comparison
- Tab 4: Bank Check Demo
- Tab 5: Multi-Digit Robustness

## Tab 4: Multi-Digit Bank Check Recognition

Tab 4 recognizes multi-digit amounts by:

1. Uploading a check amount image.
2. Converting it to grayscale.
3. Locating the main amount row.
4. Splitting the row into digit regions using vertical projection.
5. Classifying each digit region with the trained MNIST CNN.
6. Combining all predicted digits into a final amount.

This avoids external OCR libraries and keeps the system consistent with the MNIST-trained model.

## Tab 5: Multi-Digit Robustness Demo

Tab 5 extends the robustness audit from single digits to full multi-digit amounts.

It:

1. Detects each digit in the uploaded amount image.
2. Runs adversarial attacks on each digit crop.
3. Applies preprocessing defenses.
4. Reconstructs clean, attacked, and defended amounts.
5. Reports whether the attack changed the amount and whether the defense recovered it.

The result categories are:

- SUCCESS: attack changes the amount and defense restores the original amount.
- PARTIAL: attack changes the amount and defense restores at least one digit.
- ATTACK ONLY: attack changes the amount, but defense does not recover it.
- NO ATTACK: tested epsilon values do not change the amount.

## Demo Materials

Demo images are stored in:

```text
verified_samples/
```

Important folders:

```text
verified_samples/single_digits/
verified_samples/multi_digit_checks/
verified_samples/check_templates/
```

The check templates simulate a simple bank check with:

- Check border
- "$" amount box
- Payee line
- Signature line
- Handwritten digit amount

## Limitations

This system is a university AI security demo, not a production bank OCR system.

Limitations:

- The model is trained on MNIST, not real bank checks.
- It works best with clear, separated handwritten digits.
- Complex backgrounds, connected handwriting, heavy blur, or real-world check noise may reduce accuracy.
- It does not use a real OCR engine.
- It does not detect cents, written words, account numbers, dates, signatures, or fraud patterns.

## Suggested Screenshots for Report

Include screenshots of:

- Tab 1 clean prediction
- Tab 2 attack success
- Tab 3 defense comparison table
- Tab 4 multi-digit check recognition
- Tab 5 amount-level attack and defense recovery
- Check template images from `verified_samples/check_templates/`

