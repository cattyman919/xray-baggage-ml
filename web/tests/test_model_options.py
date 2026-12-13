import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest

from engines.checkpoints import PROJECT_YOLO, YOLO11_COCO, YOLOV8_COCO, YOLO_PATHS, resolve_yolo_checkpoint


class ModelOptionsTests(unittest.TestCase):
    def test_yolo_checkpoint_resolution_uses_each_variant_and_prefers_release(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in (PROJECT_YOLO, YOLO11_COCO, YOLOV8_COCO):
                self.assertIsNone(resolve_yolo_checkpoint(name, root))
                for candidate in reversed(YOLO_PATHS[name]):
                    path = root / candidate
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"checkpoint")
                    self.assertEqual(resolve_yolo_checkpoint(name, root), path.resolve())

    def test_partial_failure_keeps_successful_results_and_baselines_opt_in(self):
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
            self.assertEqual(len(picker.options), 4)
            self.assertEqual(len(picker.value), 2)
            next(button for button in app.button if button.label == "Run inspection").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(list(app.session_state["inspect_scan"].run.results), [PROJECT_YOLO])
            self.assertTrue(any("Faster R-CNN" in message.value for message in app.error))
