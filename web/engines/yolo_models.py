
import time
from pathlib import Path
from threading import Lock

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

from .checkpoints import PROJECT_YOLO, REPOSITORY, YOLO_PATHS, resolve_yolo_checkpoint

MODEL_NAME = PROJECT_YOLO
MODEL_PATH = REPOSITORY / YOLO_PATHS[PROJECT_YOLO][0]


@st.cache_resource
def load_yolo_model(checkpoint_path: Path) -> tuple[YOLO, Lock]:
    return YOLO(str(checkpoint_path)), Lock()


def run_yolo_inference(
    model_name: str,
    image: Image.Image,
    confidence: float = 0.25,
):
    checkpoint_path = resolve_yolo_checkpoint(model_name)
    if checkpoint_path is None:
        raise FileNotFoundError(f"Checkpoint missing for {model_name}")
    model, prediction_lock = load_yolo_model(checkpoint_path)

    with prediction_lock:
        start_time = time.perf_counter()
        result = model.predict(
            source=image.convert("RGB"),
            conf=confidence,
            device="cpu",
            verbose=False,
        )[0]
        inference_time = time.perf_counter() - start_time
        annotated_image = result.plot()[:, :, ::-1].copy()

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

