# Brain Tumor Detection

An MRI-based brain tumor detection system using **YOLO11n Object Detection** and an experimental **Smart Router** to select the most suitable trained model for each input image.

The system detects brain tumors, classifies them into three categories, and visualizes the detected regions using bounding boxes through a simple Gradio web interface.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Tumor Classes](#tumor-classes)
- [Models](#models)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Run the Application](#run-the-application)
- [How the Smart Router Works](#how-the-smart-router-works)
- [Important Notes](#important-notes)
- [Disclaimer](#disclaimer)

---

## Project Overview

Brain Tumor Detection is a computer vision project designed to analyze brain MRI images using YOLO11n.

Instead of relying on a single fixed detection model, the project includes multiple trained YOLO models and an experimental Smart Router that predicts which model is expected to perform best for an input image.

The selected model then performs tumor detection and generates an annotated image containing bounding boxes and class predictions.

## Features

- Brain tumor detection from MRI images.
- Bounding box localization.
- Classification into three tumor categories.
- Four trained YOLO model checkpoints.
- Experimental Smart Router for model selection.
- Confidence scores for detected objects.
- Interactive Gradio interface.
- Annotated image output and detection report.

## Tumor Classes

The system supports three classes:

| Class ID | Tumor Type |
|---|---|
| 0 | Glioma |
| 1 | Meningioma |
| 2 | Pituitary |

**Note:** The dataset also contains images without tumors. These images are represented by empty YOLO label files and are not a separate detection class.

## Models

The project contains four trained YOLO11n checkpoints:

| Model | Description |
|---|---|
| Baseline | Original trained YOLO11n model |
| SGD | Model trained using the SGD optimizer |
| AdamW | Model trained using the AdamW optimizer |
| HighResolution640 | Model trained with a higher image resolution |

The Smart Router uses image-level features to estimate the expected performance of each candidate model and selects the model with the highest predicted score.

The router does not run all four detection models on every uploaded image.

## Dataset

The project uses the **BRISC 2025 brain MRI dataset**, prepared in YOLO detection format.

### Dataset classes

- Glioma
- Meningioma
- Pituitary
- No Tumor (background images with empty label files)

### Dataset structure

The dataset folder must follow this structure:

```text
brisc2025_yolo/
└── raw/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

### Dataset configuration

The `data.yaml` file should contain:

```yaml
path: YOUR_DATASET_PATH

train: images/train
val: images/val
test: images/test

nc: 3

names:
  0: glioma
  1: meningioma
  2: pituitary
```

Replace `YOUR_DATASET_PATH` with the full path to the `raw` dataset folder.

For example:

```yaml
path: C:/Projects/Brain-Tumor-Detection/brisc2025_yolo/raw
```

**Important:** The dataset is required if you want to retrain or evaluate the models. It is not required for normal application inference when all trained model checkpoints and the Smart Router artifact are already available.

## Project Structure

The following structure shows where the application expects the model files:

```text
Brain-Tumor-Detection/
│
├── app.py
├── model_registry.py
├── smart_router.py
├── smart_router_model.pkl
├── requirements.txt
│
├── yolo11n_brisc_exp1/
│   └── weights/
│       └── best.pt
│
├── hyperparameter_tuning/
│   ├── 482dfd5020b5/
│   │   └── weights/
│   │       └── best.pt
│   │
│   ├── b708d81083f6/
│   │   └── weights/
│   │       └── best.pt
│   │
│   └── 3887a2953f4a/
│       └── weights/
│           └── best.pt
│
├── brisc2025_yolo/
│   └── raw/
│       ├── data.yaml
│       ├── images/
│       └── labels/
│
└── outputs/
```

The `outputs` folder is used for generated prediction images. The application may create it automatically.

**Do not rename the model folders or checkpoint files unless you also update their paths in `model_registry.py`.**

## Requirements

- Python 3.14.5 (the development environment version).
- pip.
- Gradio.
- Ultralytics.
- PyTorch.
- NumPy.
- Pillow.
- Joblib.
- Scikit-learn.

A CUDA-compatible GPU is optional because the application can run inference on the CPU, although inference may be slower.

## Installation

### 1. Clone the repository

```bash
git clone (https://github.com/ahmedez10/brain-tumor-detection-)
```

### 2. Open the project directory

```bash
cd Brain-Tumor-Detection
```

### 3. Create a virtual environment

```bash
py -3.14 -m venv .venv
```

### 4. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

### 5. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you do not have a `requirements.txt` file, create one containing the dependencies used by the final application, then install them.

## Configuration

Before running the application, verify the following files:

### 1. model_registry.py

This file contains the paths to the four YOLO checkpoints.

The paths are relative to the project directory:

```python
MODEL_PATHS = {
    "Baseline": BASE_DIR / "yolo11n_brisc_exp1" / "weights" / "best.pt",

    "SGD": BASE_DIR / "hyperparameter_tuning" / "482dfd5020b5" / "weights" / "best.pt",

    "AdamW": BASE_DIR / "hyperparameter_tuning" / "b708d81083f6" / "weights" / "best.pt",

    "HighResolution640": BASE_DIR / "hyperparameter_tuning" / "3887a2953f4a" / "weights" / "best.pt",
}
```

If you keep the same folder structure, you do not need to change these paths.

If you rename or move any model folder, update its corresponding path here.

### 2. smart_router.py

The Smart Router loads:

```text
smart_router_model.pkl
```

Keep this file in the main project directory, next to `smart_router.py`.

The router artifact contains the trained regression model, feature configuration, and model names.

Do not rename this file unless you update `ROUTER_PATH` in `smart_router.py`.

### 3. app.py

The application imports the model registry and Smart Router.

Make sure the following files are in the same project directory:

```text
app.py
model_registry.py
smart_router.py
smart_router_model.pkl
```

## Run the Application

After completing the installation and configuration steps, run:

```bash
python app.py
```

The Gradio application will start and display a local URL in the terminal.

Open that URL in your browser.

### Using the Application

1. Open the Brain Tumor Detection interface.
2. Upload a brain MRI image.
3. Adjust the confidence threshold if needed.
4. Run the detection.
5. View the annotated MRI image.
6. Review the predicted tumor class and confidence score.
7. Download the generated result if needed.

## How the Smart Router Works

The Smart Router is an additional experimental component designed to select a suitable YOLO model for each input image.

Its workflow:

1. Receive the uploaded MRI image.
2. Extract 12 image-level grayscale and texture features.
3. Use a trained Random Forest Regressor to predict the expected F1 score for each candidate YOLO model.
4. Select the model with the highest predicted score.
5. Pass the image to the selected YOLO model for detection.

The router was trained using per-image performance results collected from the four candidate models on the validation dataset.

**Important:** The router predicts expected model performance. It does not guarantee that the selected model will produce the best result for every new image.

## Important Notes

- Keep all four YOLO checkpoints in their expected locations.
- Keep `smart_router_model.pkl` beside `smart_router.py`.
- The dataset is not needed for ordinary inference if all required model files are available.
- The application uses CPU inference in the current implementation.
- A GPU is optional.
- The Smart Router is experimental and should not be considered a guaranteed improvement over the Baseline model.

## Disclaimer

This project is developed for educational and research purposes only.

It is not a clinically validated medical device and must not be used as a substitute for professional medical diagnosis, radiological interpretation, or medical advice.

All predictions should be reviewed by qualified medical professionals.
