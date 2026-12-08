
from pathlib import Path
from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent


MODEL_PATHS = {
    "Baseline": (
        BASE_DIR
        / "yolo11n_brisc_exp1"
        / "weights"
        / "best.pt"
    ),

    "SGD": (
        BASE_DIR
        / "hyperparameter_tuning"
        / "482dfd5020b5"
        / "weights"
        / "best.pt"
    ),

    "AdamW": (
        BASE_DIR
        / "hyperparameter_tuning"
        / "b708d81083f6"
        / "weights"
        / "best.pt"
    ),

    "HighResolution640": (
        BASE_DIR
        / "hyperparameter_tuning"
        / "3887a2953f4a"
        / "weights"
        / "best.pt"
    ),
}


def load_models():

    models = {}

    for model_name, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            print(f"Warning: {model_name} weights not found.")
            continue

        models[model_name] = YOLO(str(model_path))

        print(f"Loaded: {model_name}")

    if not models:
        raise RuntimeError("No trained models were found.")

    return models
