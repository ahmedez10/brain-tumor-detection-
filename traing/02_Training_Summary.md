# 02 — Model Training Summary

## Project
**Brain Tumor MRI Detection and Classification using YOLO11n**

This document summarizes the model-training run that was completed on Google Colab. It is documentation of the completed run, not a script for starting training again.

## Training environment

- Platform: Google Colab
- GPU: NVIDIA Tesla T4 (approximately 14.9 GB reported by CUDA)
- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- Ultralytics: 8.4.230

## Dataset

- Dataset: BRISC2025
- Dataset format: YOLO object-detection format
- Training images: 3,487
- Validation images: 697
- Test images: 697
- Classes:
  - `0`: glioma
  - `1`: meningioma
  - `2`: pituitary

The dataset scan reported zero corrupt images. Some images had no tumor annotations/background labels; these were retained as part of the dataset.

## Model and training configuration

- Model: YOLO11n
- Initial weights: `yolo11n.pt` (pretrained)
- Training epochs requested: 100
- Image size: 512 × 512
- Batch size specified in the notebook: 16
- Batch size shown in the Ultralytics training arguments: 32
- Workers: 4
- Device: CUDA (`device=0`)
- Optimizer: `auto`
- Early-stopping patience: 20
- Random seed: 42
- Saving checkpoints: enabled
- Training plots: enabled

**Batch-size note:** The notebook call specified `batch=16`, while the captured Ultralytics training output displayed `batch=32`. The captured run output should be treated as the authoritative record of the effective training arguments.

## Training output

The run was saved to:

`/content/drive/MyDrive/brain_tumor_detection/yolo11n_brisc_exp1`

The selected checkpoint is:

`yolo11n_brisc_exp1/weights/best.pt`

The trained checkpoint was downloaded and is included in this project under the `weights/` directory. Use this checkpoint for evaluation and inference; retraining is not required to run predictions.

## Held-out test-set evaluation

After training, `best.pt` was evaluated on the test split (697 images, 664 annotated instances).

| Metric | Result |
|---|---:|
| Precision | 0.903 (90.3%) |
| Recall | 0.897 (89.7%) |
| mAP@0.50 | 0.927 (92.7%) |
| mAP@0.50:0.95 | 0.617 (61.7%) |

### Per-class test results

| Class | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|
| Glioma | 0.824 | 0.791 | 0.842 | 0.522 |
| Meningioma | 0.947 | 0.950 | 0.969 | 0.725 |
| Pituitary | 0.938 | 0.951 | 0.971 | 0.606 |

These are object-detection metrics. In particular, mAP@0.50 is not the same as classification accuracy.

## Important notes

- Training was completed on Google Colab using a Tesla T4 GPU.
- This file is a summary of the completed training run. It does not retrain the model.
- The `best.pt` checkpoint is used by the later evaluation and inference stages.
- Keep the original Colab notebook and training logs as supporting evidence of the run, if available.
- This project is an educational/research prototype. It has not been clinically validated and must not be used to diagnose patients or guide medical decisions.
