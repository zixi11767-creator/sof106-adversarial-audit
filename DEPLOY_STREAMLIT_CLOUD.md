# Deploy to Streamlit Community Cloud

This guide publishes the app so other people can open it with one public link.

## Before You Start

You need:

- A GitHub account
- A Streamlit Community Cloud account
- This folder:

```text
sof106_adversarial_audit_data_ui
```

Do not upload the zip file itself to Streamlit Cloud. Upload the files inside this folder to GitHub.

## Step 1 - Check Folder Structure

Your GitHub repository must look like this:

```text
app.py
requirements.txt
runtime.txt
README.md
experiment_controller.py
data_loader.py
model.py
attacks.py
defenses.py
utils.py
train.py
models/
results/
verified_samples/
```

Important:

```text
models/custom_cnn.pt
models/resnet18_mnist.pt
```

must exist.

## Step 2 - Create GitHub Repository

1. Go to:

```text
https://github.com
```

2. Log in.

3. Click the `+` button in the top-right corner.

4. Click `New repository`.

5. Repository name:

```text
sof106-adversarial-audit
```

6. Choose:

```text
Public
```

Public is easier for Streamlit Cloud deployment.

7. Do not add a README from GitHub because this folder already has one.

8. Click:

```text
Create repository
```

## Step 3 - Upload Files to GitHub Without Git Commands

This is the easiest method.

1. Open the new GitHub repository page.

2. Click:

```text
uploading an existing file
```

or:

```text
Add file -> Upload files
```

3. Open this folder on your computer:

```text
sof106_adversarial_audit_data_ui
```

4. Select all files and folders inside it.

Do not select the parent folder itself. Select the contents inside the folder.

5. Drag them into the GitHub upload page.

6. Wait until all files finish uploading.

The two model files may take longer:

```text
models/custom_cnn.pt
models/resnet18_mnist.pt
```

7. Scroll down.

8. Commit message:

```text
initial streamlit deployment
```

9. Click:

```text
Commit changes
```

## Step 4 - Deploy on Streamlit Community Cloud

1. Go to:

```text
https://share.streamlit.io
```

or:

```text
https://streamlit.io/cloud
```

2. Log in with GitHub.

3. Click:

```text
Create app
```

or:

```text
New app
```

4. Select your repository:

```text
sof106-adversarial-audit
```

5. Branch:

```text
main
```

6. Main file path:

```text
app.py
```

7. App URL:

Choose any name, for example:

```text
sof106-bank-check-audit
```

8. Click:

```text
Deploy
```

## Step 5 - Wait for Build

Streamlit Cloud will install packages from:

```text
requirements.txt
```

This may take several minutes because PyTorch is large.

If deployment succeeds, Streamlit gives you a public URL such as:

```text
https://sof106-bank-check-audit.streamlit.app
```

Anyone with this link can open the website.

They do not need Anaconda.

They do not need to install Python.

## If Deployment Fails

### Error: file not found models/custom_cnn.pt

Fix:

Upload the `models/` folder to GitHub.

### Error: ModuleNotFoundError

Fix:

Add the missing package to:

```text
requirements.txt
```

Then commit the change. Streamlit Cloud will redeploy automatically.

### Error: app uses too much memory

Fix:

Use `CustomCNN` by default during the demo, or remove `resnet18_mnist.pt` if needed.

## Important Difference

Local app:

```text
http://localhost:8501
```

Only works on your own computer.

Cloud app:

```text
https://your-app-name.streamlit.app
```

Works for everyone with the link.

