import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image
from streamlit.testing.v1 import AppTest


class StandaloneComparisonTests(unittest.TestCase):
    def test_compare_runs_without_inspection_and_keeps_its_own_scan(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"))
        scan = Image.new("RGB", (20, 16))
        thumbnail = BytesIO()
        scan.save(thumbnail, "JPEG")
        result = {
            "image": scan,
            "count": 0,
            "inference_time": 0.05,
            "detections": pd.DataFrame(columns=["Class", "Confidence", "X1", "Y1", "X2", "Y2"]),
        }

        with (
            patch("scan_images.list_dataset_scans", return_value={"ThreatsRGB": ("compare-scan.jpg",)}),
            patch("scan_images.dataset_thumbnail", return_value=thumbnail.getvalue()),
            patch("scan_images.open_dataset_scan", return_value=scan),
            patch("engines.checkpoints.resolve_yolo_checkpoint", return_value=Path("checkpoint.pt")),
            patch("engines.faster_rcnn.resolve_checkpoint", return_value=Path("checkpoint.pth")),
            patch("engines.yolo_models.run_yolo_inference", return_value=result),
            patch("engines.faster_rcnn.run_faster_rcnn_inference", return_value=result),
        ):
            app.session_state["workspace_page"] = "Compare"
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.multiselect), 0)
            self.assertTrue(next(button for button in app.button if button.label == "Run comparison").disabled)

            next(button for button in app.button if button.label == "Select compare-scan.jpg").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["compare_scan"].name, "compare-scan.jpg")
            self.assertIsNone(app.session_state["inspect_scan"].image)

            next(button for button in app.button if button.label == "Run comparison").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state["compare_scan"].run.results), 2)
            self.assertTrue(any(heading.value == "At a glance" for heading in app.subheader))
            self.assertIsNone(app.session_state["inspect_scan"].run)

            app.radio[0].set_value("Inspect").run()
            self.assertIsNone(app.session_state["inspect_scan"].image)
            next(button for button in app.button if button.label == "Select compare-scan.jpg").click().run()
            next(button for button in app.button if button.label == "Run inspection").click().run()
            inspect_run = app.session_state["inspect_scan"].run
            next(button for button in app.button if button.label == "Compare model results").click().run()
            self.assertFalse(app.exception)
            self.assertIs(app.session_state["compare_scan"].run, inspect_run)
