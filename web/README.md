# Baggage X-ray Scan Workspace

A local Streamlit app for inspecting baggage X-ray images with the X-ray-trained YOLOv8 Large and Faster R-CNN detectors. All models run on the CPU.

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
4. Open **Compare** to pick a scan and run YOLOv8 Large and Faster R-CNN side by side. You can also open Compare from an inspection’s results to reuse that run.

Open **Training** to browse saved configuration, metrics, plots, and sample predictions for the X-ray models. The historic experiments use their original splits. The local HUMS dataset is an inspection input.

Confidence scores describe model predictions, and the app is intended for research and demonstration.

## Model checkpoints

| Detector | Checkpoint |
| --- | --- |
| YOLOv8 Large · X-ray | `models/yolov8-large.pt` |
| Faster R-CNN · X-ray | `web/models/fasterrcnn_xray_baggage.pth` or `models/faster-rcnn.pth` |

If Faster R-CNN is missing, open **Models** and select **Download Faster R-CNN checkpoint**. The app verifies the SHA-256 checksum before storing the release file in `web/models/`.

The repository includes the local HUMS dataset under `dataset/` and tracks the model weights through Git LFS. If you received the email ZIP, use the [checkpoint download links in the project README](../README.md#checkpoint-downloads) or open **Models** in the app.
