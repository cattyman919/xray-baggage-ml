# Baggage X-ray Scan Workspace

A local Streamlit app for inspecting baggage X-ray images with two object detectors trained on labeled baggage scans. You can browse the included HUMS scans or upload your own image, review the predicted boxes, and compare the two models on the same scan. Inference runs on the CPU.

- **YOLOv8 Large** predicts object classes and box locations in one pass.
- **Faster R-CNN** proposes candidate regions, then classifies them and refines their boxes.

The app is a research and demonstration tool. Confidence is a model score, and box overlap measures geometric agreement. Accuracy requires comparison with labeled examples.

## Run locally

Install Git, [Git LFS](https://git-lfs.com/), and Python 3.12. Enable Git LFS before cloning so Git downloads the model weights to their expected paths.

```sh
git lfs install
git clone https://github.com/cattyman919/xray-baggage-ml.git
cd xray-baggage-ml/web
```

Use these commands on macOS or Linux to create a virtual environment and launch Streamlit.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

Use these commands in Windows PowerShell.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run main.py
```

Open [http://localhost:8501](http://localhost:8501) or the local URL printed by Streamlit.

## Use the app

| Page | What you can do |
| --- | --- |
| **Inspect** | Filter and page through local thumbnails or upload a PNG, JPEG, BMP, or TIFF. Choose the models and minimum confidence, run detection, and switch between the original scan and the annotated results. Export the detection table as CSV. |
| **Compare** | Select a scan directly on the page and run both detectors at the same confidence cutoff. Review paired predictions, detection counts, inference times, confidence, box geometry, spatial distributions, and box overlap. |
| **Models** | Check whether the app found each trained checkpoint. |
| **Training** | Browse the saved training settings, validation and test metrics, plots, confusion matrices, and example predictions. |

The HUMS gallery supplies images for live inspection. The saved training and evaluation artifacts describe the original labeled training, validation, and test splits.

## Repository layout

| Path | Contents |
| --- | --- |
| [`web/`](web/) | Streamlit app, inference code, and tests |
| [`dataset/`](dataset/) | Local HUMS scans grouped into RGB threat scans, non-threat scans, and high- and low-energy scans |
| [`models/`](models/) | App checkpoints `yolov8-large.pt` and `faster-rcnn.pth`, tracked with Git LFS |
| [`training/`](training/) | Training notebooks, configurations, and saved evaluation artifacts |

### Checkpoint downloads

If you cloned before enabling Git LFS or a checkpoint is only a small pointer file, run the following from inside the checkout, then restart Streamlit.

```sh
git lfs install
git lfs pull
```

### Run the tests

Run the tests from `web/` with the same Python environment.

```sh
python -m unittest discover -s tests -q
```
