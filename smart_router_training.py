
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "smart_router_data" /
    "router_training_dataset.csv"
)

OUTPUT_DIR = BASE_DIR / "smart_router_data"
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_OUTPUT = BASE_DIR / "smart_router_model.pkl"
REPORT_OUTPUT = OUTPUT_DIR / "router_evaluation.json"

MODEL_NAMES = [
    "Baseline",
    "SGD",
    "AdamW",
    "HighResolution640"
]

FEATURE_COLUMNS = [f"f_{i:02d}" for i in range(12)]

TARGET_COLUMNS = [
    f"score_{name}" for name in MODEL_NAMES
]

RANDOM_STATE = 42
TEST_SIZE = 0.25


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_dataset():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Router dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = FEATURE_COLUMNS + TARGET_COLUMNS

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing feature or target values."
        )

    X = df[FEATURE_COLUMNS].astype(float)
    y = df[TARGET_COLUMNS].astype(float)

    return df, X, y


# ==========================================
# 3. EVALUATION HELPERS
# ==========================================

def evaluate_routing(y_true, y_pred):

    actual_scores = y_true.to_numpy()
    predicted_scores = np.asarray(y_pred)

    selected_indices = np.argmax(
        predicted_scores,
        axis=1
    )

    selected_actual_scores = actual_scores[
        np.arange(len(actual_scores)),
        selected_indices
    ]

    baseline_scores = actual_scores[:, 0]
    oracle_scores = np.max(actual_scores, axis=1)

    results = {
        "router_mean_f1": float(
            np.mean(selected_actual_scores)
        ),
        "baseline_mean_f1": float(
            np.mean(baseline_scores)
        ),
        "oracle_mean_f1": float(
            np.mean(oracle_scores)
        ),
        "router_gain_vs_baseline": float(
            np.mean(selected_actual_scores)
            - np.mean(baseline_scores)
        ),
        "router_selected_distribution": {}
    }

    for index, model_name in enumerate(MODEL_NAMES):

        results["router_selected_distribution"][
            model_name
        ] = int(np.sum(selected_indices == index))

    return results


# ==========================================
# 4. TRAIN AND EVALUATE
# ==========================================

def main():

    print("=" * 55)
    print("NEUROSCAN - SMART ROUTER TRAINING")
    print("=" * 55)

    df, X, y = load_dataset()

    print(f"\nTotal images: {len(df)}")
    print(f"Features: {len(FEATURE_COLUMNS)}")
    print(f"Target models: {len(MODEL_NAMES)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    print(f"\nRouter training images: {len(X_train)}")
    print(f"Router evaluation images: {len(X_test)}")

    # Multi-output regression:
    # Predict the expected F1 score of every YOLO model.

    router = RandomForestRegressor(
        n_estimators=400,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("\nTraining router...")

    router.fit(X_train, y_train)

    print("Training completed.")

    # Predictions on held-out router evaluation images.
    predictions = router.predict(X_test)

    print("\nEvaluating router...")

    routing_results = evaluate_routing(
        y_test,
        predictions
    )

    # Per-model regression error.
    regression_errors = {}

    for index, model_name in enumerate(MODEL_NAMES):

        actual = y_test.iloc[:, index].to_numpy()
        predicted = predictions[:, index]

        regression_errors[model_name] = {
            "MAE": float(
                mean_absolute_error(actual, predicted)
            ),
            "RMSE": float(
                np.sqrt(
                    mean_squared_error(actual, predicted)
                )
            )
        }

    report = {
        "dataset_images": int(len(df)),
        "training_images": int(len(X_train)),
        "evaluation_images": int(len(X_test)),
        "model_names": MODEL_NAMES,
        "routing_results": routing_results,
        "regression_errors": regression_errors
    }

    with open(REPORT_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4
        )

    # Save candidate model and feature/model order.
    artifact = {
        "router": router,
        "feature_columns": FEATURE_COLUMNS,
        "model_names": MODEL_NAMES
    }

    joblib.dump(artifact, MODEL_OUTPUT)

    print("\n" + "=" * 55)
    print("ROUTER EVALUATION RESULTS")
    print("=" * 55)

    print(
        f"\nRouter mean F1: "
        f"{routing_results['router_mean_f1']:.4f}"
    )

    print(
        f"Baseline mean F1: "
        f"{routing_results['baseline_mean_f1']:.4f}"
    )

    print(
        f"Oracle mean F1: "
        f"{routing_results['oracle_mean_f1']:.4f}"
    )

    print(
        f"Router gain vs Baseline: "
        f"{routing_results['router_gain_vs_baseline']:+.4f}"
    )

    print("\nRouter selected distribution:")

    for name, count in (
        routing_results["router_selected_distribution"].items()
    ):
        print(f"{name}: {count}")

    print("\nRegression errors:")

    for name, errors in regression_errors.items():
        print(
            f"{name}: "
            f"MAE={errors['MAE']:.4f}, "
            f"RMSE={errors['RMSE']:.4f}"
        )

    print("\nSaved candidate model:")
    print(MODEL_OUTPUT)

    print("\nSaved evaluation report:")
    print(REPORT_OUTPUT)

    print("\nTraining and evaluation completed.")


if __name__ == "__main__":
    main()
