# SOF106 Adversarial Robustness Audit - Run Guide

This guide is for a computer that has never run this project before.

## 1. Required Files

Keep this folder structure:

```text
sof106_adversarial_audit_data_ui/
├── app.py
├── experiment_controller.py
├── data_loader.py
├── model.py
├── attacks.py
├── defenses.py
├── utils.py
├── train.py
├── models/
│   ├── custom_cnn.pt
│   └── resnet18_mnist.pt
├── results/
│   └── experiment_summary.csv
└── verified_samples/
```

The app will not work correctly without the two `.pt` model files in `models/`.

## 2. Install Anaconda

Install Anaconda first:

```text
https://www.anaconda.com/download
```

After installation, open:

```text
Anaconda Prompt
```

## 3. Create Python Environment

In Anaconda Prompt, type these commands one by one.

Press `Enter` after each line.

```bat
conda create -n ai_check python=3.10 -y
```

```bat
conda activate ai_check
```

## 4. Go to the Project Folder

Use `cd` to enter this folder.

Example:

```bat
cd C:\Users\zc158\Documents\Codex\2026-06-21\you-are-a-senior-ai-software\final_submission\sof106_adversarial_audit_data_ui
```

If the folder is on another computer, replace the path with the real folder path.

Tip:
You can type `cd `, then drag the folder into Anaconda Prompt, then press `Enter`.

## 5. Install Required Packages

Install PyTorch:

```bat
pip install torch torchvision torchaudio
```

Install the app packages:

```bat
pip install streamlit matplotlib seaborn pandas numpy openpyxl pillow torchattacks
```

If installation is slow, wait. This can take several minutes.

## 6. Run the Website

Start Streamlit:

```bat
python -m streamlit run app.py
```

The terminal should show:

```text
Local URL: http://localhost:8501
```

Open this link in a browser:

```text
http://localhost:8501
```

## 7. How to Stop the Website

Go back to Anaconda Prompt and press:

```text
Ctrl + C
```

If it asks:

```text
Terminate batch job (Y/N)?
```

type:

```text
Y
```

then press `Enter`.

## 8. Test Images

Use images from:

```text
verified_samples/
```

Recommended:

```text
verified_samples/check_templates/simple_check_box_1500.png
verified_samples/check_templates/simple_check_box_9876.png
verified_samples/multi_digit_checks/plain_amount_1500.png
verified_samples/multi_digit_checks/plain_amount_9876.png
```

## 9. Important Notes

`http://localhost:8501` only works on the computer running Streamlit.

If you send this link to another person, it will not work on their computer.

To share the project, send them this full project folder or a zip file. They must install Anaconda and run the commands above.

For a live demo on one computer, keep Anaconda Prompt open while presenting.

