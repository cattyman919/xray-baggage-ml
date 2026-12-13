# Baggage X-ray Scan Workspace

A local Streamlit app for running YOLOv8 and Faster R-CNN on baggage X-ray images. It uses trained checkpoints and runs inference on the CPU.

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

1. Upload a PNG, JPG, JPEG, or BMP in **Inspect**.
2. Choose one or both models and set the minimum confidence. Select **Run inspection**.
3. Switch between the annotated predictions and the original scan. The results table shows detection counts, inference times, and individual predictions. Download detections as a CSV.
4. Open **Compare** to see both models' predictions side by side and explore confidence, box geometry, spatial distribution, and box overlap.

The example in the empty viewer is an annotated YOLOv8 evaluation image from the training folder. Confidence scores describe model predictions, and the app is intended for research and demonstration.

## Model checkpoints

The app prefers release checkpoints in `web/models/`. If those files are absent, it looks for the local trained artifacts listed below.

| Detector | Release checkpoint in `web/models/` | Repository fallback |
| --- | --- | --- |
| YOLOv8 | `yolov8_xray_best.pt` | `training/yolo/yolo_xray_detection_large/run_l_model/weights/best.pt` |
| Faster R-CNN | `fasterrcnn_xray_baggage.pth` | `models/faster-rcnn.pth` |

If a checkpoint is missing, open **Models** and select **Download missing models**. The app fetches the missing files from the project's GitHub release, verifies their SHA-256 checksums, and stores them in `web/models/`.

The repository keeps datasets and model weights outside Git. A local dataset can be placed in `dataset/` at the repository root.
