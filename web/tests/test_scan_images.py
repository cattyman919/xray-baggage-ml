import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, UnidentifiedImageError

from scan_images import decode_scan, list_dataset_scans, open_dataset_scan


class ScanImageTests(unittest.TestCase):
    def test_jpeg_is_returned_as_rgb(self):
        source = BytesIO()
        Image.new("RGB", (4, 3), (24, 90, 130)).save(source, "JPEG")
        source.seek(0)
        result = decode_scan(source)
        self.assertEqual((result.mode, result.size), ("RGB", (4, 3)))
        self.assertTrue(all(abs(a - b) <= 3 for a, b in zip(result.getpixel((0, 0)), (24, 90, 130))))

    def test_rgba_tiff_composites_transparency_on_white(self):
        source = BytesIO()
        image = Image.new("RGBA", (2, 1), (0, 100, 200, 255))
        image.putpixel((1, 0), (0, 0, 0, 0))
        image.save(source, "TIFF")
        source.seek(0)
        result = decode_scan(source)
        self.assertEqual(result.getpixel((0, 0)), (0, 100, 200))
        self.assertEqual(result.getpixel((1, 0)), (255, 255, 255))

    def test_16_bit_tiff_scales_percentiles_and_handles_constant_values(self):
        for pixels, expected in (
            ([10000, 20000, 30000], [0, 127, 255]),
            ([25700, 25700, 25700], [100, 100, 100]),
        ):
            with self.subTest(pixels=pixels):
                source = BytesIO()
                Image.fromarray(np.array([pixels], dtype=np.uint16)).save(source, "TIFF")
                source.seek(0)
                result = np.asarray(decode_scan(source))
                np.testing.assert_array_equal(result[0, :, 0], expected)
                np.testing.assert_array_equal(result[0, :, 0], result[0, :, 2])

    def test_listing_excludes_unsupported_files_and_symlinks(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            root = base / "dataset"
            self.assertEqual(list_dataset_scans(root), {})
            group = root / "ThreatsRGB"
            group.mkdir(parents=True)
            (group / "scan.JPG").touch()
            (group / "notes.xml").touch()
            (group / "external.jpg").symlink_to(base / "external.jpg")
            (base / "external.jpg").touch()
            self.assertEqual(list_dataset_scans(root), {"ThreatsRGB": ("scan.JPG",)})
            for filename in ("../../external.jpg", "external.jpg"):
                with self.subTest(filename=filename), self.assertRaises(ValueError):
                    open_dataset_scan(root, "ThreatsRGB", filename)
            with self.assertRaises(FileNotFoundError):
                open_dataset_scan(root, "ThreatsRGB", "gone.jpg")
            with self.assertRaises(UnidentifiedImageError):
                open_dataset_scan(root, "ThreatsRGB", "scan.JPG")
