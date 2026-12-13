"""Read saved training outputs without running the notebooks."""

import json
import re
from pathlib import Path

import pandas as pd

TRAINING_ROOT = Path(__file__).resolve().parent.parent / "training"
YOLO_ROOT = TRAINING_ROOT / "yolo"
FASTER_ROOT = TRAINING_ROOT / "fast-rcnn"
YOLO_RUNS = YOLO_ROOT / "yolo_xray_detection_large"
YOLO_TRAINING = YOLO_RUNS / "run_l_model"
YOLO_TEST = YOLO_RUNS / "run_l_model_test_eval"
YOLO_NOTEBOOK = YOLO_ROOT / "yolo_large (15 epoch).ipynb"
CONFIG_NOTES = TRAINING_ROOT / "Training Configuration All Models.md"

YOLO_VALIDATION_COLUMNS = {
    "metrics/precision(B)": "Precision",
    "metrics/recall(B)": "Recall",
    "metrics/mAP50(B)": "mAP@50",
    "metrics/mAP50-95(B)": "mAP@50–95",
}
FASTER_MAP_KEYS = {
    "map": "mAP@50–95",
    "map_50": "mAP@50",
    "map_75": "mAP@75",
}


def read_yolo_epochs(path: Path) -> pd.DataFrame:
    epochs = pd.read_csv(path)
    epochs.columns = epochs.columns.str.strip()
    columns = ["epoch", *YOLO_VALIDATION_COLUMNS]
    if epochs.empty or not set(columns).issubset(epochs.columns):
        raise ValueError("Expected YOLO epoch and validation columns")
    return epochs.rename(columns=YOLO_VALIDATION_COLUMNS)


def read_yolo_test_metrics(path: Path) -> dict[str, float]:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    labels = {"mAP50-95": "mAP@50–95", "mAP50": "mAP@50", "mAP75": "mAP@75"}
    for cell in notebook.get("cells", []):
        output_text = []
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                output_text.append("".join(output.get("text", [])))
        output = "\n".join(output_text)
        if "--- Test Set Evaluation Metrics ---" not in output:
            continue
        metrics = {
            labels[key]: float(value)
            for key, value in re.findall(r"^(mAP50-95|mAP50|mAP75) \(Box\): ([0-9.]+)\s*$", output, re.M)
        }
        if len(metrics) == len(labels):
            return metrics
    raise ValueError("Expected test metrics in the YOLO notebook output")


def faster_evaluation_path(split: str, root: Path = FASTER_ROOT) -> Path:
    if split not in {"valid", "test"}:
        raise ValueError("Unknown Faster R-CNN evaluation split")
    return root / f"evaluation_results_fasterrcnn_{split}"


def read_faster_metrics(path: Path) -> dict[str, float]:
    metrics = json.loads(path.read_text(encoding="utf-8"))
    return {label: float(metrics[key]) for key, label in FASTER_MAP_KEYS.items()}


def read_faster_classes(path: Path) -> pd.DataFrame:
    classes = pd.read_csv(path)
    if classes.empty or "Class" not in classes.columns:
        raise ValueError("Expected a per-class evaluation table")
    return classes


def gallery_images(directory: Path, patterns: tuple[str, ...]) -> tuple[Path, ...]:
    files = {path for pattern in patterns for path in directory.glob(pattern)}
    return tuple(sorted(
        path for path in files if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ))


def yolo_gallery() -> dict[str, dict[str, tuple[Path, ...]]]:
    return {
        "Training and validation": {
            "Learning curves": gallery_images(YOLO_TRAINING, ("results.png", "*_curve.png")),
            "Confusion matrices": gallery_images(YOLO_TRAINING, ("confusion_matrix*.png",)),
            "Validation predictions": gallery_images(YOLO_TRAINING, ("val_batch*_pred.jpg",)),
            "Training batches and labels": gallery_images(YOLO_TRAINING, (
                "train_batch*.jpg", "labels*.jpg", "val_batch*_labels.jpg",
            )),
        },
        "Test": {
            "Evaluation curves": gallery_images(YOLO_TEST, ("*_curve.png",)),
            "Confusion matrices": gallery_images(YOLO_TEST, ("confusion_matrix*.png",)),
            "Test predictions": (
                *gallery_images(YOLO_TEST, ("val_batch*_pred.jpg",)),
                *gallery_images(YOLO_RUNS / "run_l_model_preds", ("*.jpg",)),
            ),
            "Test labels": gallery_images(YOLO_TEST, ("val_batch*_labels.jpg",)),
        },
    }


def faster_gallery(directory: Path) -> dict[str, tuple[Path, ...]]:
    return {
        "Evaluation curves and scores": gallery_images(directory, ("*curve*.png", "*scores*.png", "*points*.png")),
        "Confusion matrices": gallery_images(directory, ("*confusion_matrix*.png",)),
        "Sample predictions": gallery_images(directory, ("*_sample_predictions/*.jpg",)),
    }
