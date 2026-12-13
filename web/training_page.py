"""Streamlit presentation of the checked-in training and evaluation records."""

import logging
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pandas as pd
import streamlit as st
from PIL import Image

from scan_images import decode_scan
from training_artifacts import (
    CONFIG_NOTES,
    TRAINING_ROOT,
    YOLO_NOTEBOOK,
    YOLO_TRAINING,
    YOLO_VALIDATION_COLUMNS,
    faster_evaluation_path,
    faster_gallery,
    read_faster_classes,
    read_faster_metrics,
    read_yolo_epochs,
    read_yolo_test_metrics,
    yolo_gallery,
)

logger = logging.getLogger(__name__)
T = TypeVar("T")

YOLO_RUN = "YOLOv8 Large · X-ray"
FASTER_RUN = "Faster R-CNN · X-ray"
BASELINES = ("YOLO11 Nano · COCO", "YOLOv8 Large · COCO")


def read_artifact(path: Path, reader: Callable[[Path], T]) -> T | None:
    try:
        return reader(path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, Image.DecompressionBombError):
        logger.warning("Could not read training artifact %s", path, exc_info=True)
        st.info(f"Saved artifact unavailable · {path.name}")
        return None


def source_download(path: Path, key: str) -> None:
    contents = read_artifact(path, Path.read_bytes)
    if contents is not None:
        st.download_button(
            f"Source file · {path.name}",
            contents,
            file_name=path.name,
            key=key,
            on_click="ignore",
        )
        st.caption(path.relative_to(TRAINING_ROOT.parent).as_posix())


def metrics_row(metrics: dict[str, float]) -> None:
    for (label, value), column in zip(metrics.items(), st.columns(len(metrics))):
        column.metric(label, f"{value:.1%}")


def display_configuration(model: str) -> None:
    with st.expander("Training configuration"):
        if model == YOLO_RUN:
            st.markdown(
                "- **Starting weights** — YOLOv8 Large pretrained on COCO.\n"
                "- **Training** — 15 epochs, batches of 8, with inputs resized to 640 × 640 pixels.\n"
                "- **Optimization** — Ultralytics selected AdamW automatically. "
                "The run used a three-epoch warmup and mosaic augmentation.\n"
                "- **Validation** — Evaluated the validation split after each epoch "
                "and saved the best checkpoint for test evaluation."
            )
            path = YOLO_TRAINING / "args.yaml"
            saved_config = read_artifact(path, lambda file: file.read_text(encoding="utf-8"))
            if saved_config is not None:
                st.code(saved_config, language="yaml")
                source_download(path, "yolo_config_source")
        else:
            st.markdown(
                "- **Starting weights** — COCO-pretrained Faster R-CNN with a ResNet-50 FPN backbone.\n"
                "- **Training** — Two epochs, with batches of two for training and one for evaluation. "
                "The detector predicts five foreground classes plus background.\n"
                "- **Optimization** — SGD with a learning rate of 0.002, momentum of 0.9, "
                "weight decay of 0.0005, and a StepLR scheduler.\n"
                "- **Validation** — Recorded validation loss after each epoch, then evaluated "
                "the validation and test splits separately."
            )
        source_download(CONFIG_NOTES, "training_notes_source")


def display_yolo_results(split: str) -> dict[str, tuple[Path, ...]]:
    if split == "Test":
        metrics = read_artifact(YOLO_NOTEBOOK, read_yolo_test_metrics)
        if metrics is not None:
            st.subheader("Test metrics")
            metrics_row(metrics)
            source_download(YOLO_NOTEBOOK, "yolo_test_source")
    else:
        path = YOLO_TRAINING / "results.csv"
        epochs = read_artifact(path, read_yolo_epochs)
        if epochs is not None:
            st.subheader("Validation scores by epoch")
            validation = epochs.set_index("epoch")[list(YOLO_VALIDATION_COLUMNS.values())]
            st.line_chart(validation, x_label="Epoch", y_label="Score")
            st.caption("Scores use the validation split at each epoch.")
            source_download(path, "yolo_epochs_source")
    return yolo_gallery()[split]


def display_faster_results(split: str) -> dict[str, tuple[Path, ...]]:
    prefix = {"Validation": "valid", "Test": "test"}[split]
    directory = faster_evaluation_path(prefix)
    metrics_path = directory / f"{prefix}_map_metrics.json"
    metrics = read_artifact(metrics_path, read_faster_metrics)
    if metrics is not None:
        st.subheader(f"{split} metrics")
        metrics_row(metrics)
        source_download(metrics_path, "faster_metrics_source")

    class_path = directory / f"{prefix}_per_class_metrics.csv"
    classes: pd.DataFrame | None = read_artifact(class_path, read_faster_classes)
    if classes is not None:
        st.subheader(f"{split} results by class")
        st.dataframe(classes, hide_index=True, width="stretch")
        source_download(class_path, "faster_class_source")
    return faster_gallery(directory)


def display_gallery(gallery: dict[str, tuple[Path, ...]], split: str) -> None:
    st.subheader(f"{split} gallery")
    category, artifact = st.columns(2)
    with category:
        group = st.selectbox("Artifact category", list(gallery))
    files = gallery[group]
    if not files:
        st.info("No saved images are available for this category.")
        return
    with artifact:
        selected = st.selectbox("Saved image", files, format_func=lambda path: path.name)
    image = read_artifact(selected, decode_scan)
    if image is not None:
        st.image(image, caption=f"{split} · {group} · {selected.name}", width="stretch")
        source_download(selected, "gallery_image_source")


def display_training() -> None:
    st.title("Training and evaluation")
    st.write("Explore the project’s saved training runs, held-out evaluation scores, and example predictions.")
    st.caption("These records describe the original training data and splits. The HUMS scans in Inspect are for trying the models live.")
    model = st.selectbox("Training model", [YOLO_RUN, FASTER_RUN, *BASELINES])
    if model in BASELINES:
        st.info("This checkpoint was pretrained on COCO. The repository has no project training run for this baseline.")
        return

    display_configuration(model)
    available_splits = ["Training and validation", "Test"] if model == YOLO_RUN else ["Validation", "Test"]
    split = st.radio("Evaluation split", available_splits, horizontal=True, key=f"training_split_{model}")
    gallery = display_yolo_results(split) if model == YOLO_RUN else display_faster_results(split)
    st.caption(
        "Precision measures the share of predictions that match a label. Recall measures the share "
        "of labeled objects detected. mAP summarizes precision across recall levels and classes "
        "at the specified box-overlap threshold or range."
    )
    st.divider()
    display_gallery(gallery, split)
