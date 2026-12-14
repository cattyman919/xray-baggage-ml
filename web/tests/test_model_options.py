import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from engines.checkpoints import (
    FASTER_RCNN_CHECKPOINT,
    LFS_POINTER_HEADER,
    PROJECT_YOLO,
    YOLO_CHECKPOINT,
    checkpoint_state,
    resolve_yolo_checkpoint,
)
from engines.faster_rcnn import resolve_checkpoint as resolve_faster_rcnn_checkpoint


class ModelOptionsTests(unittest.TestCase):
    def test_yolo_uses_only_the_renamed_trained_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            old_path = root / "web" / "models" / "yolov8_xray_best.pt"
            old_path.parent.mkdir(parents=True)
            old_path.write_bytes(b"old checkpoint")
            self.assertIsNone(resolve_yolo_checkpoint(root))

            path = root / YOLO_CHECKPOINT
            path.parent.mkdir()
            path.touch()
            self.assertIsNone(resolve_yolo_checkpoint(root))
            path.write_bytes(LFS_POINTER_HEADER + b"\noid sha256:1234\nsize 87647539\n")
            self.assertEqual(checkpoint_state(path), "pointer")
            self.assertIsNone(resolve_yolo_checkpoint(root))
            path.write_bytes(b"project checkpoint")
            self.assertEqual(resolve_yolo_checkpoint(root), path.resolve())

    def test_faster_rcnn_skips_legacy_lfs_pointer(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / "web" / "models" / "fasterrcnn_xray_baggage.pth"
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(LFS_POINTER_HEADER + b"\nsize 165814164\n")
            expected = root / FASTER_RCNN_CHECKPOINT
            expected.parent.mkdir()
            with (
                patch("engines.faster_rcnn.MODEL_PATH", legacy),
                patch("engines.faster_rcnn.PROJECT_DIR", root / "web"),
            ):
                self.assertIsNone(resolve_faster_rcnn_checkpoint())
                expected.write_bytes(b"project checkpoint")
                self.assertEqual(resolve_faster_rcnn_checkpoint(), expected)

    def test_missing_models_show_recovery_links_and_disable_comparison(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"))
        with (
            patch("engines.checkpoints.resolve_yolo_checkpoint", return_value=None),
            patch("engines.faster_rcnn.resolve_checkpoint", return_value=None),
            patch("engines.checkpoints.checkpoint_state", return_value="missing"),
        ):
            app.session_state["workspace_page"] = "Compare"
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(next(button for button in app.button if button.label == "Run comparison").disabled)
            next(button for button in app.button if button.label == "Set up models").click().run()
            self.assertFalse(app.exception)
            self.assertEqual([warning.value for warning in app.warning], ["Checkpoint missing."] * 2)
            links = [item.proto.url for item in app.get("link_button")]
            self.assertEqual(len(links), 2)
            self.assertTrue(links[0].endswith("/models/yolov8-large.pt"))
            self.assertTrue(links[1].endswith("/models/faster-rcnn.pth"))

    def test_partial_failure_keeps_successful_results_with_only_two_models(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"))
        scan = Image.new("RGB", (16, 16))
        detections = pd.DataFrame(columns=["Class", "Confidence", "X1", "Y1", "X2", "Y2"])
        checkpoint = Path("example.pt")
        with (
            patch("engines.checkpoints.resolve_yolo_checkpoint", return_value=checkpoint),
            patch("engines.faster_rcnn.resolve_checkpoint", return_value=checkpoint),
            patch("engines.faster_rcnn.run_faster_rcnn_inference", side_effect=ValueError("bad model")),
            patch("engines.yolo_models.run_yolo_inference", return_value={
                "image": scan, "count": 0, "inference_time": 0.01, "detections": detections,
            }),
        ):
            app.run()
            app.session_state["inspect_scan"].image = scan
            app.run()
            self.assertFalse(app.exception)
            picker = app.multiselect[0]
            self.assertEqual(picker.options, ["YOLOv8 Large · X-ray", "Faster R-CNN · X-ray"])
            self.assertEqual(len(picker.value), 2)
            next(button for button in app.button if button.label == "Run inspection").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(list(app.session_state["inspect_scan"].run.results), [PROJECT_YOLO])
            self.assertTrue(any("Faster R-CNN" in message.value for message in app.error))
