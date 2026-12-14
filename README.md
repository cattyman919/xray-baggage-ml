# Baggage X-ray Scan Workspace

A local Streamlit app for inspecting baggage X-ray images with two object detectors trained on labeled baggage scans. You can browse the included HUMS scans or upload your own image, review the predicted boxes, and compare the two models on the same scan. Inference runs on the CPU.

- **YOLOv8 Large** predicts object classes and box locations in one pass.
- **Faster R-CNN** proposes candidate regions, then classifies them and refines their boxes.

The app is a research and demonstration tool. Confidence is a model score, and box overlap measures geometric agreement. Accuracy requires comparison with labeled examples.

## See the app in action

The 4:14 narrated demo follows a scan from the local gallery to the prediction viewer, explains how each detector finds candidate objects, and shows how changing the confidence cutoff affects the results.

[![Annotated baggage X-ray in the scan viewer. Open the MP4 demo.](docs/screenshots/annotated-scan.jpg)](https://github.com/cattyman919/xray-baggage-ml/releases/download/v0.1.0/baggage-xray-demo.mp4)

[Open the captioned demo video (MP4)](https://github.com/cattyman919/xray-baggage-ml/releases/download/v0.1.0/baggage-xray-demo.mp4)

| Local scan gallery | Side-by-side predictions | Saved evaluation plots |
| --- | --- | --- |
| ![Searchable local gallery with baggage X-ray thumbnails](docs/screenshots/inspect-gallery.jpg) | ![YOLOv8 Large and Faster R-CNN predictions on one scan](docs/screenshots/compare-models.jpg) | ![Saved F1 confidence curve in the Training gallery](docs/screenshots/training-curve.jpg) |

## Run locally

Use Python 3.12. You can [download the project ZIP with the dataset and full model weights](https://github.com/cattyman919/xray-baggage-ml/releases/download/v0.1.0/xray-baggage-ml-v0.1.0.zip), extract it, and open a terminal in its `web/` folder.

If you received the smaller email ZIP, extract it and follow [checkpoint downloads](#checkpoint-downloads) before running inference. The email ZIP includes sample scans, a selection of training plots and predictions, the presentation PDF, and a captioned demo video. Find the full dataset, training gallery, and source history in the [GitHub repository](https://github.com/cattyman919/xray-baggage-ml).

To clone instead, install Git and [Git LFS](https://git-lfs.com/). Enable Git LFS before cloning so Git downloads the model weights to their expected paths.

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

For the email ZIP, create a `models/` folder next to `web/` and save the two checkpoints there using these filenames.

| Download | Save as |
| --- | --- |
| [YOLOv8 Large](https://media.githubusercontent.com/media/cattyman919/xray-baggage-ml/v0.1.0/models/yolov8-large.pt) | `models/yolov8-large.pt` |
| [Faster R-CNN](https://media.githubusercontent.com/media/cattyman919/xray-baggage-ml/v0.1.0/models/faster-rcnn.pth) | `models/faster-rcnn.pth` |

You can start the app before downloading the weights to browse sample scans and saved training results. After saving both files, open **Models** and select **Recheck checkpoints**. **Inspect** can run with one available model. **Compare** requires both.

If you used Git to clone the repository and a checkpoint is a small pointer file, run the following from inside the checkout.

```sh
git lfs install
git lfs pull
```

### Run the tests

Run the tests from `web/` with the same Python environment.

```sh
python -m unittest discover -s tests -q
```
