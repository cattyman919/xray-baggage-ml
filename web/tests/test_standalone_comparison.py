import unittest
from contextlib import contextmanager
from csv import DictReader
from io import BytesIO, StringIO
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest


def detection_result(rows=()):
    return {
        "image": Image.new("RGB", (20, 16)),
        "count": len(rows),
        "inference_time": 0.05,
        "detections": pd.DataFrame(rows, columns=["Class", "Confidence", "X1", "Y1", "X2", "Y2"]),
    }


@contextmanager
def comparison_app(yolo_result, faster_result):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"))
    scan = Image.new("RGB", (20, 16))
    thumbnail = BytesIO()
    scan.save(thumbnail, "JPEG")
    with (
        patch("scan_images.list_dataset_scans", return_value={"ThreatsRGB": ("compare-scan.jpg",)}),
        patch("scan_images.dataset_thumbnail", return_value=thumbnail.getvalue()),
        patch("scan_images.open_dataset_scan", return_value=scan),
        patch("engines.checkpoints.resolve_yolo_checkpoint", return_value=Path("checkpoint.pt")),
        patch("engines.faster_rcnn.resolve_checkpoint", return_value=Path("checkpoint.pth")),
        patch("engines.yolo_models.run_yolo_inference", return_value=yolo_result) as yolo,
        patch("engines.faster_rcnn.run_faster_rcnn_inference", return_value=faster_result) as faster,
    ):
        if isinstance(faster_result, Exception):
            faster.side_effect = faster_result
        app.session_state["workspace_page"] = "Compare"
        app.run()
        yield app, yolo, faster


class StandaloneComparisonTests(unittest.TestCase):
    def test_compare_runs_without_inspection_and_keeps_its_own_scan(self):
        with comparison_app(detection_result(), detection_result()) as (app, _, _):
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

    def test_comparison_csv_contains_only_successful_detections(self):
        empty = detection_result()
        yolo = detection_result([("0", 0.85, 1, 2, 11, 12)])
        faster = detection_result([("Class 2", 0.65, 2, 3, 12, 13)])
        scenarios = (
            ("both successful", yolo, faster, ["YOLOv8 Large · X-ray", "Faster R-CNN · X-ray"]),
            ("partial failure", yolo, ValueError("test model failure"), ["YOLOv8 Large · X-ray"]),
            ("empty", empty, empty, []),
        )
        for name, yolo_result, faster_result, expected_models in scenarios:
            with (
                self.subTest(name=name),
                comparison_app(yolo_result, faster_result) as (app, _, _),
                patch("streamlit.download_button", wraps=st.download_button) as download,
            ):
                next(button for button in app.button if button.label == "Select compare-scan.jpg").click().run()
                next(button for button in app.button if button.label == "Run comparison").click().run()
                self.assertFalse(app.exception)
                if not expected_models:
                    download.assert_not_called()
                    self.assertIn("No detections to export for this comparison.", [item.value for item in app.info])
                    continue
                download.assert_called_once()
                self.assertEqual(download.call_args.kwargs["file_name"], "xray-comparison-detections.csv")
                reader = DictReader(StringIO(download.call_args.args[1].decode("utf-8")))
                self.assertEqual(reader.fieldnames, ["Model", "Class", "Confidence", "X1", "Y1", "X2", "Y2"])
                rows = list(reader)
                self.assertEqual([row["Model"] for row in rows], expected_models)
                self.assertEqual(rows[0], dict(zip(reader.fieldnames, [
                    "YOLOv8 Large · X-ray", "0", "0.85", "1", "2", "11", "12",
                ])))

    def test_adjusting_iou_updates_matches_without_rerunning_inference(self):
        # Half-width offset gives these equal-size boxes an IoU of one third.
        yolo_result = detection_result([("0", 0.85, 0, 0, 10, 10)])
        faster_result = detection_result([("Class 2", 0.65, 5, 0, 15, 10)])
        with comparison_app(yolo_result, faster_result) as (app, yolo, faster):
            next(button for button in app.button if button.label == "Select compare-scan.jpg").click().run()
            next(button for button in app.button if button.label == "Run comparison").click().run()
            slider = app.slider(key="compare_iou_threshold")
            self.assertEqual(slider.value, 0.50)
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Matched box pairs"), "0")

            slider.set_value(0.30).run()
            self.assertFalse(app.exception)
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Matched box pairs"), "1")
            self.assertIn("#### Matched detection pairs", [item.value for item in app.markdown])

            app.slider(key="compare_iou_threshold").set_value(0.40).run()
            self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Matched box pairs"), "0")
            self.assertIn("No detection pairs reached IoU ≥ 0.40.", [item.value for item in app.info])
            yolo.assert_called_once()
            faster.assert_called_once()
