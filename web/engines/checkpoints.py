"""Local YOLO checkpoint candidates in selection order."""

from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
PROJECT_YOLO = "YOLOv8 X-ray (Best)"
YOLO11_COCO = "yolo11n-coco"
YOLOV8_COCO = "yolov8l-coco"
YOLO_PATHS = {
    PROJECT_YOLO: (
        Path("web/models/yolov8_xray_best.pt"),
        Path("training/yolo/yolo_xray_detection_large/run_l_model/weights/best.pt"),
    ),
    YOLO11_COCO: (Path("models/yolo11n.pt"),),
    YOLOV8_COCO: (Path("models/yolov8l.pt"),),
}


def resolve_yolo_checkpoint(model_name: str, root: Path = REPOSITORY) -> Path | None:
    for relative_path in YOLO_PATHS[model_name]:
        path = root / relative_path
        if path.is_file() and path.stat().st_size > 0:
            return path.resolve()
    return None
