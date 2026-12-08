
from pathlib import Path
from uuid import uuid4

import gradio as gr
from PIL import Image

from model_registry import load_models
from smart_router import select_model


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load all registered YOLO models.
models = load_models()

if "Baseline" not in models:
    raise RuntimeError("Baseline model is required but was not loaded.")


# ==========================================
# 2. TUMOR DETECTION
# ==========================================

def detect_tumor(image, confidence):

    if image is None:
        return (
            None,
            "Please upload an MRI image.",
            "Waiting for image.",
            None
        )

    try:
        image = image.convert("RGB")

        # Step 1: Smart Router selects the model.
        selected_model_name, router_message = select_model(image)

        # Step 2: Validate selected model.
        if selected_model_name not in models:
            selected_model_name = "Baseline"
            router_message = (
                "Fallback: selected model unavailable. "
                "Using Baseline."
            )

        selected_model = models[selected_model_name]

        # Step 3: Run YOLO detection.
        results = selected_model.predict(
            source=image,
            conf=confidence,
            imgsz=512,
            device="cpu",
            verbose=False
        )

        result = results[0]

        # Step 4: Draw bounding boxes.
        annotated = result.plot()[:, :, ::-1]
        output_image = Image.fromarray(annotated)

        output_path = (
            OUTPUT_DIR / f"scan_{uuid4().hex[:10]}.png"
        )

        output_image.save(output_path)

        # Step 5: Build detection report.
        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                score = float(box.conf[0])

                class_name = selected_model.names[class_id]

                detections.append(
                    f"- **{class_name.title()}** — "
                    f"{score * 100:.1f}% confidence"
                )

        if detections:

            report = (
                "### Examination Report\n\n"
                f"**Selected Model:** {selected_model_name}\n\n"
                f"**Router:** {router_message}\n\n"
                f"**Detected regions:** {len(detections)}\n\n"
                + "\n".join(detections)
            )

            status = (
                f"Analysis completed: {len(detections)} "
                f"detection(s) using {selected_model_name}."
            )

        else:

            report = (
                "### Examination Report\n\n"
                f"**Selected Model:** {selected_model_name}\n\n"
                f"**Router:** {router_message}\n\n"
                "No tumor detection was returned above the selected "
                "confidence threshold.\n\n"
                "This does not establish that the MRI is tumor-free."
            )

            status = (
                f"Analysis completed: no detections. "
                f"Model: {selected_model_name}."
            )

        return (
            output_image,
            report,
            status,
            str(output_path)
        )

    except Exception as error:

        return (
            None,
            f"Analysis error: {error}",
            "Analysis failed.",
            None
        )


# ==========================================
# 3. CLEAR INTERFACE
# ==========================================

def clear_all():

    return (
        None,
        None,
        "Waiting for image.",
        None,
        None
    )


# ==========================================
# 4. GRADIO INTERFACE
# ==========================================

with gr.Blocks(title="Brain Tumor Detection") as demo:

    gr.Markdown(
        """
        # Brain Tumor Detection
        ### Brain MRI Analysis and Tumor Detection System

        Upload a brain MRI image to analyze it using
        the Smart Router and trained YOLO models.
        """
    )

    with gr.Tab("MRI Examination"):

        with gr.Row():

            input_image = gr.Image(
                label="Upload MRI Image",
                type="pil"
            )

            output_image = gr.Image(
                label="Detection Result",
                type="pil",
                interactive=False
            )

        confidence = gr.Slider(
            minimum=0.1,
            maximum=0.9,
            value=0.25,
            step=0.05,
            label="Confidence Threshold"
        )

        with gr.Row():

            analyze_btn = gr.Button(
                "Analyze MRI",
                variant="primary"
            )

            clear_btn = gr.Button("Clear")

        status = gr.Textbox(
            label="Examination Status",
            value="Waiting for image.",
            interactive=False
        )

        report = gr.Markdown(
            "Upload an MRI image and click Analyze MRI."
        )

        download = gr.File(
            label="Download Analyzed Image",
            interactive=False
        )

    with gr.Tab("Model Information"):

        gr.Markdown(
            """
            ## Model Information

            | Property | Value |
            |---|---|
            | Detection Architecture | YOLO11n |
            | Model Selection | Smart Router |
            | Available Models | 4 |
            | Input Resolution | 512 × 512 |
            | Inference Device | CPU |

            ## Available Models

            - Baseline
            - SGD
            - AdamW
            - HighResolution640

            ## Detection Classes

            - Glioma
            - Meningioma
            - Pituitary

            The Smart Router analyzes image features and selects
            a YOLO model before performing tumor detection.
            """
        )

    gr.Markdown(
        """
        ---
        **Disclaimer:** NeuroScan is an educational research prototype.
        It is not a medical diagnostic tool and does not replace
        professional medical assessment.
        """
    )

    analyze_btn.click(
        fn=detect_tumor,
        inputs=[input_image, confidence],
        outputs=[
            output_image,
            report,
            status,
            download
        ]
    )

    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[
            input_image,
            output_image,
            status,
            report,
            download
        ]
    )


# ==========================================
# 5. LAUNCH APPLICATION
# ==========================================

if __name__ == "__main__":

    demo.launch(
        allowed_paths=[str(OUTPUT_DIR.resolve())]
    )
