"""Resolve the trained YOLOv8 Large checkpoint for the workspace."""

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
PROJECT_YOLO = "YOLOv8 X-ray (Best)"
YOLO_CHECKPOINT = Path("models/yolov8-large.pt")


def resolve_yolo_checkpoint(root: Path = REPOSITORY) -> Path | None:
    path = root / YOLO_CHECKPOINT
    if path.is_file() and path.stat().st_size > 0:
        return path.resolve()
    return None
