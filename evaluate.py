
from pathlib import Path
from ultralytics import YOLO

PROJECT_DIR = Path(r"C:\Users\ahmed\OneDrive\Desktop\final ai pro")
MODEL_PATH = MODEL_PATH = PROJECT_DIR / "yolo11n_brisc_exp1" / "weights" / "best.pt"
DATA_YAML = PROJECT_DIR / "brisc2025_yolo" / "raw" / "data.yaml"
RESULTS_DIR = PROJECT_DIR / "03_Evaluation" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO(str(MODEL_PATH))

results = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=512,
    batch=8,
    device="cpu",
    plots=True,
    project=str(RESULTS_DIR),
    name="test_evaluation"
)

print("\nTest Evaluation Completed")
print("Precision:", results.box.mp)
print("Recall:", results.box.mr)
print("mAP50:", results.box.map50)
print("mAP50-95:", results.box.map)
print("Results saved in:", RESULTS_DIR / "test_evaluation")
