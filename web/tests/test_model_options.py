import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from engines.checkpoints import PROJECT_YOLO, YOLO_CHECKPOINT, resolve_yolo_checkpoint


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
            path.write_bytes(b"project checkpoint")
            self.assertEqual(resolve_yolo_checkpoint(root), path.resolve())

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
