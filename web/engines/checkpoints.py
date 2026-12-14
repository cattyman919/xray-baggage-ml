"""Locate the trained checkpoints and detect incomplete local copies."""

from pathlib import Path
from typing import Literal

REPOSITORY = Path(__file__).resolve().parents[2]
PROJECT_YOLO = "YOLOv8 X-ray (Best)"
YOLO_CHECKPOINT = Path("models/yolov8-large.pt")
FASTER_RCNN_CHECKPOINT = Path("models/faster-rcnn.pth")
CHECKPOINT_DOWNLOAD_BASE = "https://media.githubusercontent.com/media/cattyman919/xray-baggage-ml/v0.1.0"
LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"


def checkpoint_state(path: Path) -> Literal["ready", "missing", "empty", "pointer", "unreadable"]:
    """Check availability without loading or deserializing the checkpoint."""
    try:
        with path.open("rb") as checkpoint:
            header = checkpoint.read(len(LFS_POINTER_HEADER))
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unreadable"
    if not header:
        return "empty"
    if header == LFS_POINTER_HEADER:
        return "pointer"
    return "ready"


def resolve_yolo_checkpoint(root: Path = REPOSITORY) -> Path | None:
    path = root / YOLO_CHECKPOINT
    if checkpoint_state(path) == "ready":
        return path.resolve()
    return None
