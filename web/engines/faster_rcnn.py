
from pathlib import Path
import time

import pandas as pd
import streamlit as st
import torch

from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor

from .checkpoints import FASTER_RCNN_CHECKPOINT, checkpoint_state


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "fasterrcnn_xray_baggage.pth"

MODEL_NAME = "Faster R-CNN ResNet50-FPN"

NUM_CLASSES = 6  # 5 object classes + background
DEVICE = torch.device("cpu")


def resolve_checkpoint() -> Path | None:
    for path in (MODEL_PATH, PROJECT_DIR.parent / FASTER_RCNN_CHECKPOINT):
        if checkpoint_state(path) == "ready":
            return path
    return None


@st.cache_resource
def load_faster_rcnn_model(checkpoint_path):
    # Create the architecture without downloading pretrained weights.
    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=NUM_CLASSES
    )

    # Load the existing trained checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint, strict=True)
    model.to(DEVICE)
    model.eval()

    return model


def run_faster_rcnn_inference(
    model_name: str,
    image: Image.Image,
    confidence: float = 0.25
):
    if model_name != MODEL_NAME:
        raise ValueError(f"Unknown model: {model_name}")

    checkpoint_path = resolve_checkpoint()
    if checkpoint_path is None:
        raise FileNotFoundError(f"Faster R-CNN checkpoint unavailable. Open Models to set up {FASTER_RCNN_CHECKPOINT}.")
    model = load_faster_rcnn_model(checkpoint_path)

    image_rgb = image.convert("RGB")
    image_tensor = to_tensor(image_rgb).to(DEVICE)

    start_time = time.perf_counter()

    with torch.inference_mode():
        prediction = model([image_tensor])[0]

    inference_time = time.perf_counter() - start_time

    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    detections = []
    annotated_image = image_rgb.copy()
    draw = ImageDraw.Draw(annotated_image)

    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for box, label, score in zip(boxes, labels, scores):
        confidence_score = float(score.item())

        if confidence_score < confidence:
            continue

        class_id = int(label.item())

        # Class names are not available in the checkpoint.
        class_name = f"Class {class_id}"

        x1, y1, x2, y2 = [
            float(value) for value in box.tolist()
        ]

        detections.append({
            "Class": class_name,
            "Confidence": round(confidence_score, 4),
            "X1": round(x1, 2),
            "Y1": round(y1, 2),
            "X2": round(x2, 2),
            "Y2": round(y2, 2)
        })

        draw.rectangle(
            [(x1, y1), (x2, y2)],
            outline="red",
            width=3
        )

        label_text = f"{class_name}: {confidence_score:.2f}"

        text_box = draw.textbbox(
            (x1, y1),
            label_text,
            font=font
        )

        text_height = text_box[3] - text_box[1]

        text_y = max(0, y1 - text_height - 6)

        draw.rectangle(
            [
                (x1, text_y),
                (text_box[2] + 4, text_y + text_height + 4)
            ],
            fill="red"
        )

        draw.text(
            (x1 + 2, text_y + 2),
            label_text,
            fill="white",
            font=font
        )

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

    class_names = {
        0: "Background",
        1: "Class 1",
        2: "Class 2",
        3: "Class 3",
        4: "Class 4",
        5: "Class 5"
    }

    return {
        "model": MODEL_NAME,
        "image": annotated_image,
        "detections": detection_df,
        "count": len(detections),
        "inference_time": inference_time,
        "classes": class_names
    }
