# SOF106 Adversarial Robustness Audit

Adversarial Robustness Audit of an AI-based Bank Check Recognition System.

This Streamlit app demonstrates:

- Clean handwritten digit prediction
- FGSM and PGD adversarial attacks
- Input preprocessing defenses
- Robustness grading
- Multi-digit bank check recognition
- Multi-digit amount-level attack and defense demo

## Main File

```text
app.py
```

## Required Model Files

The app expects:

```text
models/custom_cnn.pt
models/resnet18_mnist.pt
```

These files are included in this deployment folder.

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Recommended Test Images

Use images in:

```text
verified_samples/check_templates/
verified_samples/multi_digit_checks/
verified_samples/single_digits/
```

## Notes

This is a university AI security demo. The system uses MNIST-trained models to simulate handwritten bank check amount recognition. It is not a production OCR or banking security system.

