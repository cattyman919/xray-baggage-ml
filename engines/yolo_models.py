
from pathlib import Path
import time

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "yolov8_xray_best.pt"

MODEL_NAME = "YOLOv8 X-ray (Best)"


@st.cache_resource
def load_yolo_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return YOLO(str(MODEL_PATH))


def run_yolo_inference(
    model_name: str,
    image: Image.Image,
    confidence: float = 0.25
):
    if model_name != MODEL_NAME:
        raise ValueError(f"Unknown model: {model_name}")

    model = load_yolo_model()

    start_time = time.perf_counter()

    results = model.predict(
        source=image.convert("RGB"),
        conf=confidence,
        device="cpu",
        verbose=False
    )

    inference_time = time.perf_counter() - start_time

    result = results[0]

    annotated_image = result.plot()
    annotated_image = annotated_image[:, :, ::-1].copy()

    detections = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

            class_name = result.names.get(
                class_id,
                str(class_id)
            )

            detections.append({
                "Class": class_name,
                "Confidence": round(score, 4),
                "X1": round(x1, 2),
                "Y1": round(y1, 2),
                "X2": round(x2, 2),
                "Y2": round(y2, 2)
            })

    detection_df = pd.DataFrame(
        detections,
        columns=[
            "Class",
            "Confidence",
            "X1",
            "Y1",
            "X2",
            "Y2"
        ]
    )

    return {
        "model": MODEL_NAME,
        "image": annotated_image,
        "detections": detection_df,
        "count": len(detections),
        "inference_time": inference_time,
        "classes": result.names
    }

