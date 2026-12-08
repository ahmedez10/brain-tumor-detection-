
from pathlib import Path
import gc
import yaml
import numpy as np
import pandas as pd
import torch

from PIL import Image
from ultralytics import YOLO
from tqdm import tqdm


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = BASE_DIR / "brisc2025_yolo" / "raw" / "data.yaml"

OUTPUT_DIR = BASE_DIR / "smart_router_data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_CSV = OUTPUT_DIR / "router_training_dataset.csv"

MODELS = {
    "Baseline": BASE_DIR / "yolo11n_brisc_exp1" / "weights" / "best.pt",
    "SGD": BASE_DIR / "hyperparameter_tuning" / "482dfd5020b5" / "weights" / "best.pt",
    "AdamW": BASE_DIR / "hyperparameter_tuning" / "b708d81083f6" / "weights" / "best.pt",
    "HighResolution640": BASE_DIR / "hyperparameter_tuning" / "3887a2953f4a" / "weights" / "best.pt",
}

IMAGE_SIZE = 512
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50
NMS_IOU = 0.70

DEVICE = "cpu"

CLASS_NAMES = {
    0: "glioma",
    1: "meningioma",
    2: "pituitary"
}


# ==========================================
# 2. IMAGE FEATURE EXTRACTION
# Must match smart_router.py
# ==========================================

def extract_image_features(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((128, 128))

    image_array = np.asarray(image, dtype=np.float32) / 255.0
    grayscale = np.mean(image_array, axis=2)

    mean_value = np.mean(grayscale)

    features = [
        float(mean_value),
        float(np.std(grayscale)),
        float(np.min(grayscale)),
        float(np.max(grayscale)),
        float(np.percentile(grayscale, 25)),
        float(np.percentile(grayscale, 50)),
        float(np.percentile(grayscale, 75)),
        float(np.mean(np.abs(np.diff(grayscale, axis=0)))),
        float(np.mean(np.abs(np.diff(grayscale, axis=1)))),
        float(np.mean(grayscale < 0.25)),
        float(np.mean(grayscale > 0.75)),
        float(np.mean(np.abs(grayscale - mean_value)))
    ]

    return features


# ==========================================
# 3. DATASET PATHS
# ==========================================

def get_validation_images():

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_root = Path(config.get("path", DATA_YAML.parent))

    if not dataset_root.is_absolute():
        dataset_root = (DATA_YAML.parent / dataset_root).resolve()

    val_path = Path(config["val"])

    if not val_path.is_absolute():
        val_path = dataset_root / val_path

    if not val_path.exists():
        raise FileNotFoundError(f"Validation images not found: {val_path}")

    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    image_paths = sorted(
        path for path in val_path.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not image_paths:
        raise RuntimeError("No validation images were found.")

    return image_paths


def get_label_path(image_path):

    parts = list(image_path.parts)

    if "images" not in parts:
        raise ValueError(f"Cannot locate images folder in: {image_path}")

    index = parts.index("images")
    parts[index] = "labels"

    return Path(*parts).with_suffix(".txt")


# ==========================================
# 4. LOAD GROUND TRUTH
# ==========================================

def load_ground_truth(image_path):

    label_path = get_label_path(image_path)

    if not label_path.exists():
        return []

    with Image.open(image_path) as image:
        width, height = image.size

    ground_truth = []

    with open(label_path, "r", encoding="utf-8") as file:
        for line in file:

            values = line.strip().split()

            if len(values) != 5:
                continue

            class_id, cx, cy, box_w, box_h = map(float, values)

            x1 = (cx - box_w / 2) * width
            y1 = (cy - box_h / 2) * height
            x2 = (cx + box_w / 2) * width
            y2 = (cy + box_h / 2) * height

            ground_truth.append({
                "class_id": int(class_id),
                "box": [x1, y1, x2, y2]
            })

    return ground_truth


# ==========================================
# 5. IOU AND DETECTION SCORING
# ==========================================

def calculate_iou(box_a, box_b):

    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def calculate_detection_score(ground_truth, predictions):

    candidates = []

    for gt_index, gt in enumerate(ground_truth):

        for pred_index, pred in enumerate(predictions):

            if gt["class_id"] != pred["class_id"]:
                continue

            iou = calculate_iou(gt["box"], pred["box"])

            if iou >= IOU_THRESHOLD:
                candidates.append((iou, gt_index, pred_index))

    candidates.sort(reverse=True)

    matched_gt = set()
    matched_predictions = set()

    for iou, gt_index, pred_index in candidates:

        if gt_index in matched_gt:
            continue

        if pred_index in matched_predictions:
            continue

        matched_gt.add(gt_index)
        matched_predictions.add(pred_index)

    tp = len(matched_gt)
    fp = len(predictions) - tp
    fn = len(ground_truth) - tp

    denominator = (2 * tp) + fp + fn

    if denominator == 0:
        f1 = 1.0
    else:
        f1 = (2 * tp) / denominator

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "F1": f1
    }


# ==========================================
# 6. RUN ONE MODEL ON VALIDATION IMAGES
# ==========================================

def evaluate_model(model_name, model_path, image_paths):

    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_name} checkpoint not found: {model_path}"
        )

    print(f"\nLoading model: {model_name}")

    model = YOLO(str(model_path))

    model_scores = {}

    results_stream = model.predict(
        source=[str(path) for path in image_paths],
        imgsz=IMAGE_SIZE,
        conf=CONF_THRESHOLD,
        iou=NMS_IOU,
        device=DEVICE,
        batch=8,
        stream=True,
        verbose=False
    )

    for image_path, result in tqdm(
        zip(image_paths, results_stream),
        total=len(image_paths),
        desc=model_name
    ):

        ground_truth = load_ground_truth(image_path)

        predictions = []

        if result.boxes is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)

            for box, class_id in zip(boxes, classes):

                predictions.append({
                    "class_id": int(class_id),
                    "box": box.tolist()
                })

        score = calculate_detection_score(
            ground_truth,
            predictions
        )

        model_scores[str(image_path.resolve())] = score

    del results_stream
    del model

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Finished: {model_name}")

    return model_scores


# ==========================================
# 7. BUILD ROUTER DATASET
# ==========================================

def main():

    print("=" * 55)
    print("NEUROSCAN - SMART ROUTER DATASET BUILDER")
    print("=" * 55)

    image_paths = get_validation_images()

    print(f"\nValidation images: {len(image_paths)}")
    print(f"Models to evaluate: {len(MODELS)}")
    print(f"Device: {DEVICE}")

    all_scores = {}

    for model_name, model_path in MODELS.items():

        all_scores[model_name] = evaluate_model(
            model_name,
            model_path,
            image_paths
        )

    print("\nBuilding feature dataset...")

    rows = []

    for image_path in tqdm(image_paths, desc="Extracting features"):

        image_key = str(image_path.resolve())

        row = {
            "image_path": image_key
        }

        features = extract_image_features(image_path)

        for index, value in enumerate(features):
            row[f"f_{index:02d}"] = value

        model_f1_scores = {}

        for model_name in MODELS:

            score_data = all_scores[model_name][image_key]

            model_f1_scores[model_name] = score_data["F1"]

            row[f"score_{model_name}"] = score_data["F1"]
            row[f"TP_{model_name}"] = score_data["TP"]
            row[f"FP_{model_name}"] = score_data["FP"]
            row[f"FN_{model_name}"] = score_data["FN"]

        max_score = max(model_f1_scores.values())

        # Baseline wins ties to provide a stable fallback.
        if model_f1_scores["Baseline"] == max_score:
            best_model = "Baseline"
        else:
            best_model = max(
                model_f1_scores,
                key=model_f1_scores.get
            )

        sorted_scores = sorted(
            model_f1_scores.values(),
            reverse=True
        )

        winner_margin = sorted_scores[0] - sorted_scores[1]

        row["Best_Model"] = best_model
        row["WinnerMargin"] = winner_margin

        rows.append(row)

    dataset = pd.DataFrame(rows)

    dataset.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 55)
    print("DATASET GENERATION COMPLETED")
    print("=" * 55)

    print(f"\nTotal images: {len(dataset)}")
    print(f"Saved to: {OUTPUT_CSV}")

    print("\nBest model distribution:")
    print(dataset["Best_Model"].value_counts())

    print("\nAverage per-image F1:")
    for model_name in MODELS:
        print(
            f"{model_name}: "
            f"{dataset[f'score_{model_name}'].mean():.4f}"
        )

    print("\nAverage winner margin:")
    print(f"{dataset['WinnerMargin'].mean():.4f}")

    print("\nDataset preview:")
    print(dataset.head())


if __name__ == "__main__":
    main()
