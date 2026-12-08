
from pathlib import Path
import joblib
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent

ROUTER_PATH = BASE_DIR / "smart_router_model.pkl"

FALLBACK_MODEL = "Baseline"


def extract_image_features(image):

    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    image = image.convert("RGB").resize((128, 128))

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

    return np.asarray(features, dtype=np.float32).reshape(1, -1)


def load_router():

    if not ROUTER_PATH.exists():
        return None

    try:
        artifact = joblib.load(ROUTER_PATH)

        if not isinstance(artifact, dict):
            raise ValueError("Invalid router artifact.")

        router = artifact.get("router")

        if router is None or not hasattr(router, "predict"):
            raise ValueError("Invalid router model.")

        if artifact.get("feature_columns") != [
            f"f_{i:02d}" for i in range(12)
        ]:
            raise ValueError("Feature configuration mismatch.")

        if not artifact.get("model_names"):
            raise ValueError("Model names are missing.")

        return artifact

    except Exception as error:
        print(f"Router loading failed: {error}")
        return None


def select_model(image):

    artifact = load_router()

    if artifact is None:
        return FALLBACK_MODEL, "Fallback: router unavailable."

    try:
        features = extract_image_features(image)

        router = artifact["router"]
        model_names = artifact["model_names"]

        predicted_scores = router.predict(features)[0]

        if len(predicted_scores) != len(model_names):
            raise ValueError("Router output mismatch.")

        selected_index = int(np.argmax(predicted_scores))
        selected_model = model_names[selected_index]

        return (
            selected_model,
            f"Predicted F1: {predicted_scores[selected_index]:.4f}"
        )

    except Exception as error:
        return FALLBACK_MODEL, f"Fallback: {error}"
