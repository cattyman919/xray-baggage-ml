import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from scan_images import dataset_thumbnail


class ScanGalleryTests(unittest.TestCase):
    def test_thumbnail_stays_small_and_preserves_aspect_ratio(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            group = root / "ThreatsRGB"
            group.mkdir()
            Image.new("RGB", (1200, 600), "navy").save(group / "example.jpg")
            with Image.open(BytesIO(dataset_thumbnail(root, "ThreatsRGB", "example.jpg"))) as thumb:
                self.assertEqual(thumb.size, (280, 140))

    def test_only_current_page_loads_and_selection_survives_paging(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"))
        filenames = tuple(f"gallery-test-{number:02d}.jpg" for number in range(1, 26))
        scan = Image.new("RGB", (16, 16))
        jpeg = BytesIO()
        scan.save(jpeg, format="JPEG")
        st.cache_data.clear()

        with (
            patch("scan_images.list_dataset_scans", return_value={"ThreatsRGB": filenames}),
            patch("scan_images.dataset_thumbnail", return_value=jpeg.getvalue()) as thumbnail,
            patch("scan_images.open_dataset_scan", return_value=scan) as full_scan,
        ):
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual([call.args[2] for call in thumbnail.call_args_list], list(filenames[:12]))
            full_scan.assert_not_called()

            next(button for button in app.button if button.label == f"Select {filenames[0]}").click().run()
            self.assertEqual(app.session_state["inspect_scan"].name, filenames[0])
            full_scan.assert_called_once()

            next(button for button in app.button if button.label == "Next").click().run()
            self.assertFalse(app.exception)
            self.assertEqual([call.args[2] for call in thumbnail.call_args_list], list(filenames[:24]))
            self.assertEqual(app.session_state["inspect_scan"].name, filenames[0])
            full_scan.assert_called_once()

            app.text_input[0].set_value("25").run()
            self.assertTrue(next(button for button in app.button if button.label == "Next").disabled)
            self.assertEqual(thumbnail.call_args.args[2], filenames[-1])
            self.assertEqual(app.session_state["inspect_gallery_page"], 1)
