# Baggage X-ray Scan Workspace

A local Streamlit app for inspecting baggage X-ray images with two X-ray-trained detectors and two general-purpose COCO baselines. All models run on the CPU.

## Run locally

Use Python 3.10 or newer. From the repository root on macOS or Linux:

```sh
cd web
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

On Windows, use `python -m venv .venv` and activate it in PowerShell with `.venv\Scripts\Activate.ps1` before installing the dependencies and running Streamlit. Open the local URL printed by Streamlit.

## Inspect a scan

1. In **Inspect**, browse the local HUMS gallery 12 thumbnails at a time. Filter by dataset group or filename and click a thumbnail to open the scan and jump to the viewer. Local browsing includes RGB, pseudocolor, and 16-bit high- and low-energy images. Use **Upload a scan instead** for a PNG, JPEG, BMP, or TIFF from outside the dataset.
2. Choose detection models and set the minimum confidence. The two X-ray detectors are selected by default when available. Select **Run inspection**.
3. Review the annotated predictions and original scan in the full-width viewer. Use the image’s fullscreen control to inspect a small box more closely. The results table shows detection counts, inference times, and individual predictions. Download detections as a CSV.
4. Open **Compare** to pick a scan and two or more models, then run the comparison directly. You can also open Compare from an inspection’s results to reuse that run. When more than two models succeed, choose a pair for the side-by-side predictions and box overlap.

Open **Training** to browse saved configuration, metrics, plots, and sample predictions for the X-ray models. The historic experiments use their original splits. The local HUMS dataset is an inspection input.

Confidence scores describe model predictions, and the app is intended for research and demonstration.

## Model checkpoints

The app prefers release checkpoints in `web/models/`. If those files are absent, it looks for the local trained artifacts listed below.

| Detector | Release checkpoint in `web/models/` | Repository fallback |
| --- | --- | --- |
| YOLOv8 Large · X-ray | `yolov8_xray_best.pt` | `training/yolo/yolo_xray_detection_large/run_l_model/weights/best.pt` |
| Faster R-CNN · X-ray | `fasterrcnn_xray_baggage.pth` | `models/faster-rcnn.pth` |

For an opt-in COCO baseline, put `yolo11n.pt` or `yolov8l.pt` in the repository-root `models/` directory.

If an X-ray checkpoint is missing, open **Models** and select **Download missing models**. The app fetches the missing files from the project's GitHub release, verifies their SHA-256 checksums, and stores them in `web/models/`.

The repository keeps datasets and model weights outside Git. A local dataset can be placed in `dataset/` at the repository root.
