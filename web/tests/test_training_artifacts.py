import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from training_artifacts import (
    YOLO_NOTEBOOK,
    YOLO_TRAINING,
    faster_evaluation_path,
    faster_gallery,
    gallery_images,
    read_faster_metrics,
    read_yolo_epochs,
    read_yolo_test_metrics,
    yolo_gallery,
)


class TrainingArtifactTests(unittest.TestCase):
    def test_saved_runs_load_metrics_and_prediction_images(self):
        self.assertFalse(read_yolo_epochs(YOLO_TRAINING / "results.csv").empty)
        self.assertIn("mAP@50–95", read_yolo_test_metrics(YOLO_NOTEBOOK))
        self.assertTrue(yolo_gallery()["Test"]["Test predictions"])
        for split in ("valid", "test"):
            with self.subTest(split=split):
                directory = faster_evaluation_path(split)
                scores = read_faster_metrics(directory / f"{split}_map_metrics.json")
                self.assertIn("mAP@50", scores)
                self.assertTrue(faster_gallery(directory)["Sample predictions"])

    def test_missing_and_invalid_artifacts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(gallery_images(root / "missing", ("*.jpg",)), ())
            with self.assertRaises(FileNotFoundError):
                read_faster_metrics(root / "missing.json")
            bad_csv = root / "results.csv"
            bad_csv.write_text("epoch,wrong-column\n1,0.5\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_yolo_epochs(bad_csv)
            notebook = root / "run.ipynb"
            notebook.write_text('{"cells":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_yolo_test_metrics(notebook)
