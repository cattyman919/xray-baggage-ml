# X-Ray Luggage Inspection Framework

A local Streamlit application for X-ray baggage image inspection using two trained object-detection models:

- YOLOv8
- Faster R-CNN ResNet50-FPN

The application supports image upload, confidence-threshold adjustment, detection visualization, detection tables, and comparative analysis of model outputs.

## Project contents

```text
XRay-Luggage-Inspection-Framework/
├── main.py
├── engines/
│   ├── __init__.py
│   ├── yolo_models.py
│   └── faster_rcnn.py
├── utils/
├── models/                  # created automatically when checkpoints are downloaded
├── requirements.txt
└── README.md
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer
- Internet connection on the first launch, so the trained model checkpoints can be downloaded

## Installation (Windows / PowerShell)

1. Download the ZIP archive of the `XRay-Luggage-Inspection-Framework` branch and extract it.
2. Open PowerShell in the extracted project folder.
3. Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

4. Install the CPU builds of PyTorch and Torchvision:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

5. Install the remaining dependencies:

```powershell
python -m pip install -r requirements.txt
```

6. Start the application:

```powershell
streamlit run main.py
```

Streamlit will print a local URL (normally `http://localhost:8501`) in the terminal.

## Automatic model download

The trained checkpoints are distributed as assets of the public GitHub Release [`models` / `v1.0-models`](https://github.com/mneochengrustno/Works/releases/tag/v1.0-models), rather than being stored directly in the source-code branch.

On the first launch, `main.py` checks the local `models/` directory. If either checkpoint is missing, the application downloads it automatically and verifies its SHA-256 checksum before saving it:

| Model | Checkpoint file |
|---|---|
| YOLOv8 | `yolov8_xray_best.pt` |
| Faster R-CNN | `fasterrcnn_xray_baggage.pth` |

Downloaded files are saved in `models/`. Existing non-empty local checkpoint files are not downloaded again. An internet connection is therefore required only for the initial download (or when a checkpoint is missing).

If a download fails, check the internet connection and restart the application. The download is performed into a temporary file; an incomplete or checksum-invalid file is not installed as a model checkpoint.

## Run locally

```powershell
streamlit run main.py
```

The application runs locally and performs model inference on the CPU. It is an experimental software prototype and should not be used as a certified or standalone airport security screening system.
