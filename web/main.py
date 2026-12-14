import hashlib
import logging
import os
import tempfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, replace
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from engines.checkpoints import (
    CHECKPOINT_DOWNLOAD_BASE,
    FASTER_RCNN_CHECKPOINT,
    YOLO_CHECKPOINT,
    checkpoint_state,
    resolve_yolo_checkpoint,
)
from engines.faster_rcnn import (
    MODEL_NAME as FASTER_RCNN_MODEL_NAME,
    MODEL_PATH as FASTER_RCNN_MODEL_PATH,
    resolve_checkpoint as resolve_faster_rcnn_checkpoint,
    run_faster_rcnn_inference,
)
from engines.yolo_models import (
    MODEL_NAME as YOLO_MODEL_NAME,
    run_yolo_inference,
)

from scan_images import (
    DATASET_GROUPS,
    SCAN_SUFFIXES,
    dataset_thumbnail,
    decode_scan,
    list_dataset_scans,
    open_dataset_scan,
)

from training_page import display_training


st.set_page_config(
    page_title="Baggage X-ray | Scan Workspace",
    page_icon=":material/radar:",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_DIR.parent / "dataset"
SCANS_PER_PAGE = 12
DETECTION_EXPORT_COLUMNS = ["Model", "Class", "Confidence", "X1", "Y1", "X2", "Y2"]
st.markdown(
    f"<style>{(PROJECT_DIR / 'workspace.css').read_text()}</style>",
    unsafe_allow_html=True,
)

MODELS = {
    YOLO_MODEL_NAME: {
        "label": "YOLOv8 Large · X-ray",
        "path": resolve_yolo_checkpoint(),
        "placement": YOLO_CHECKPOINT,
        "color": "#35D6D0",
        "vocabulary": "Five X-ray classes · IDs 0–4",
        "function": run_yolo_inference,
        "card_key": "guide_yolo",
        "description": "A single-stage model that predicts object classes and bounding boxes in one pass.",
    },
    FASTER_RCNN_MODEL_NAME: {
        "label": "Faster R-CNN · X-ray",
        "color": "#579BFF",
        "vocabulary": "Five X-ray classes · IDs 1–5",
        "path": resolve_faster_rcnn_checkpoint(),
        "placement": FASTER_RCNN_CHECKPOINT,
        "function": run_faster_rcnn_inference,
        "card_key": "guide_faster",
        "description": "A two-stage model with a ResNet-50 FPN backbone that proposes regions before classifying objects.",
    },
}


def prepare_detection_frame(result, image_width, image_height):
    """Create a numeric, geometry-enriched detection table."""
    required_columns = ["Class", "Confidence", "X1", "Y1", "X2", "Y2"]
    detections = result.get("detections", pd.DataFrame()).copy()

    for column in required_columns:
        if column not in detections.columns:
            detections[column] = np.nan

    detections = detections[required_columns].copy()
    detections["Class"] = detections["Class"].fillna("Unknown").astype(str)

    numeric_columns = ["Confidence", "X1", "Y1", "X2", "Y2"]
    for column in numeric_columns:
        detections[column] = pd.to_numeric(detections[column], errors="coerce")

    detections = detections.dropna(subset=["Confidence", "X1", "Y1", "X2", "Y2"])

    if detections.empty:
        return detections

    width = max(float(image_width), 1.0)
    height = max(float(image_height), 1.0)
    image_area = width * height
    image_diagonal = float(np.hypot(width, height))

    detections["Box Width (px)"] = (detections["X2"] - detections["X1"]).clip(lower=0)
    detections["Box Height (px)"] = (detections["Y2"] - detections["Y1"]).clip(lower=0)
    detections["Box Area (px²)"] = (
        detections["Box Width (px)"] * detections["Box Height (px)"]
    )
    detections["Area (% image)"] = detections["Box Area (px²)"] / image_area * 100.0

    safe_height = detections["Box Height (px)"].replace(0, np.nan)
    detections["Aspect Ratio"] = detections["Box Width (px)"] / safe_height

    detections["Center X (px)"] = (detections["X1"] + detections["X2"]) / 2.0
    detections["Center Y (px)"] = (detections["Y1"] + detections["Y2"]) / 2.0
    detections["Center X (%)"] = detections["Center X (px)"] / width * 100.0
    detections["Center Y (%)"] = detections["Center Y (px)"] / height * 100.0

    center_distance = np.hypot(
        detections["Center X (px)"] - width / 2.0,
        detections["Center Y (px)"] - height / 2.0
    )
    detections["Center Offset (% diagonal)"] = center_distance / image_diagonal * 100.0

    margin_x = width * 0.10
    margin_y = height * 0.10
    detections["Near Image Edge"] = (
        (detections["Center X (px)"] <= margin_x)
        | (detections["Center X (px)"] >= width - margin_x)
        | (detections["Center Y (px)"] <= margin_y)
        | (detections["Center Y (px)"] >= height - margin_y)
    )

    # 4 x 4 occupancy grid; useful as a coarse spatial-spread descriptor.
    grid_x = np.clip((detections["Center X (%)"] / 25.0).astype(int), 0, 3)
    grid_y = np.clip((detections["Center Y (%)"] / 25.0).astype(int), 0, 3)
    detections["Grid Cell"] = grid_y.astype(str) + "-" + grid_x.astype(str)

    return detections


def summarize_detections(model_name, result, detections, image_width, image_height):
    """Calculate descriptive inference and bounding-box statistics."""
    count = int(len(detections))
    inference_time = max(float(result.get("inference_time", 0.0)), 0.0)
    confidence = detections["Confidence"].dropna() if count else pd.Series(dtype=float)
    areas = detections["Area (% image)"].dropna() if count else pd.Series(dtype=float)
    aspect = detections["Aspect Ratio"].replace([np.inf, -np.inf], np.nan).dropna() if count else pd.Series(dtype=float)
    offsets = detections["Center Offset (% diagonal)"].dropna() if count else pd.Series(dtype=float)

    if count:
        class_distribution = detections["Class"].value_counts(normalize=True)
        class_entropy = float(-(class_distribution * np.log2(class_distribution)).sum())
        grid_occupancy = float(detections["Grid Cell"].nunique() / 16.0 * 100.0)
        edge_share = float(detections["Near Image Edge"].mean() * 100.0)
    else:
        class_entropy = 0.0
        grid_occupancy = 0.0
        edge_share = 0.0

    megapixels = max((float(image_width) * float(image_height)) / 1_000_000.0, 1e-12)

    return {
        "Model": model_name,
        "Detections": count,
        "Inference Time (s)": inference_time,
        "Detections per Second (image-level)": count / max(inference_time, 1e-12),
        "Detections per Megapixel": count / megapixels,
        "Mean Confidence": float(confidence.mean()) if not confidence.empty else 0.0,
        "Median Confidence": float(confidence.median()) if not confidence.empty else 0.0,
        "Confidence Std. Dev.": float(confidence.std(ddof=0)) if not confidence.empty else 0.0,
        "Mean Box Area (% image)": float(areas.mean()) if not areas.empty else 0.0,
        "Median Box Area (% image)": float(areas.median()) if not areas.empty else 0.0,
        "Mean Box Aspect Ratio": float(aspect.mean()) if not aspect.empty else 0.0,
        "Mean Center Offset (% diagonal)": float(offsets.mean()) if not offsets.empty else 0.0,
        "Grid Occupancy (%)": grid_occupancy,
        "Near-edge Detections (%)": edge_share,
        "Class Entropy (bits)": class_entropy,
        "Aggregate Box Area (% image)": float(areas.sum()) if not areas.empty else 0.0,
    }


def calculate_iou(box_a, box_b):
    """Intersection over Union for two [x1, y1, x2, y2] boxes."""
    x_left = max(float(box_a[0]), float(box_b[0]))
    y_top = max(float(box_a[1]), float(box_b[1]))
    x_right = min(float(box_a[2]), float(box_b[2]))
    y_bottom = min(float(box_a[3]), float(box_b[3]))

    intersection_width = max(0.0, x_right - x_left)
    intersection_height = max(0.0, y_bottom - y_top)
    intersection = intersection_width * intersection_height

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_model_boxes(detections_a, detections_b, iou_threshold=0.50):
    """Greedy one-to-one, class-agnostic matching by descending IoU."""
    candidates = []
    coords = ["X1", "Y1", "X2", "Y2"]

    for index_a, row_a in detections_a.iterrows():
        box_a = row_a[coords].to_numpy(dtype=float)
        for index_b, row_b in detections_b.iterrows():
            box_b = row_b[coords].to_numpy(dtype=float)
            overlap = calculate_iou(box_a, box_b)
            if overlap >= iou_threshold:
                candidates.append((overlap, index_a, index_b))

    candidates.sort(reverse=True, key=lambda item: item[0])
    used_a = set()
    used_b = set()
    matches = []

    for overlap, index_a, index_b in candidates:
        if index_a in used_a or index_b in used_b:
            continue
        used_a.add(index_a)
        used_b.add(index_b)
        matches.append({
            "Model A detection": int(index_a) + 1,
            "Model B detection": int(index_b) + 1,
            "IoU": float(overlap),
            "Confidence A": float(detections_a.loc[index_a, "Confidence"]),
            "Confidence B": float(detections_b.loc[index_b, "Confidence"]),
        })

    unmatched = [
        {"Model": "Model A", "Unmatched detections": len(detections_a) - len(used_a)},
        {"Model": "Model B", "Unmatched detections": len(detections_b) - len(used_b)},
    ]
    return matches, unmatched


def style_analytics_figure(fig, height=390):
    """Apply the application's dark visual style to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(8,15,28,0.25)",
        font=dict(family="Inter", color="#EAF2FF", size=12),
        title_font=dict(family="Inter", size=17, color="#FFFFFF"),
        legend_title_font=dict(color="#EAF2FF"),
        margin=dict(l=35, r=20, t=65, b=45),
        height=height,
        hoverlabel=dict(
            bgcolor="#14243A",
            bordercolor="#35D6D0",
            font=dict(color="#FFFFFF", family="Inter")
        )
    )
    fig.update_layout(
        legend=dict(
            font=dict(family="Inter", size=12, color="#FFFFFF"),
            title_font=dict(family="Inter", size=12, color="#FFFFFF")
        )
    )
    fig.update_xaxes(
        gridcolor="rgba(160,190,220,0.12)",
        zerolinecolor="rgba(160,190,220,0.18)",
        linecolor="rgba(160,190,220,0.25)",
        tickfont=dict(family="Inter", size=11, color="#FFFFFF"),
        title_font=dict(family="Inter", size=12, color="#FFFFFF"),
        automargin=True
    )
    fig.update_yaxes(
        gridcolor="rgba(160,190,220,0.12)",
        zerolinecolor="rgba(160,190,220,0.18)",
        linecolor="rgba(160,190,220,0.25)",
        tickfont=dict(family="Inter", size=11, color="#FFFFFF"),
        title_font=dict(family="Inter", size=12, color="#FFFFFF"),
        automargin=True
    )
    return fig



MODEL_RELEASE_TAG = "v1.0-models"
MODEL_RELEASE_BASE_URL = (
    "https://github.com/mneochengrustno/Works/releases/download/"
    f"{MODEL_RELEASE_TAG}"
)

FASTER_RCNN_ASSET = {
    "path": FASTER_RCNN_MODEL_PATH,
    "url": f"{MODEL_RELEASE_BASE_URL}/fasterrcnn_xray_baggage.pth",
    "sha256": "3573de244cf41db3adeb7511aa7ca749b4ecc66dd62ce27a7da2df9f7382ed1e",
}


def download_checkpoint(asset, progress_bar=None):
    """Download one public GitHub Release asset and verify its SHA-256 hash."""
    target_path = asset["path"]
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Do not download a checkpoint that is already present locally.
    if checkpoint_state(target_path) == "ready":
        return False

    with tempfile.NamedTemporaryFile(
        dir=target_path.parent, prefix=target_path.name + ".", suffix=".download", delete=False
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    request = urllib.request.Request(
        asset["url"],
        headers={
            "User-Agent": "XRay-Luggage-Inspection-Framework/1.0",
            "Accept": "application/octet-stream",
        },
    )

    digest = hashlib.sha256()
    bytes_downloaded = 0

    try:
        # urllib follows GitHub's redirect to the release-asset storage.
        with urllib.request.urlopen(request, timeout=120) as response:
            content_length = response.headers.get("Content-Length")
            total_bytes = int(content_length) if content_length else 0

            with temporary_path.open("wb") as output_file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break

                    output_file.write(chunk)
                    digest.update(chunk)
                    bytes_downloaded += len(chunk)

                    if progress_bar is not None and total_bytes > 0:
                        progress_bar.progress(
                            min(bytes_downloaded / total_bytes, 1.0)
                        )

        if bytes_downloaded == 0:
            raise RuntimeError("GitHub returned an empty file.")

        if total_bytes > 0 and bytes_downloaded != total_bytes:
            raise RuntimeError(
                f"Incomplete download: received {bytes_downloaded} of "
                f"{total_bytes} bytes."
            )

        actual_sha256 = digest.hexdigest()
        expected_sha256 = asset["sha256"]

        if actual_sha256.lower() != expected_sha256.lower():
            raise RuntimeError(
                "SHA-256 verification failed. The downloaded file does not "
                "match the checkpoint published in the GitHub Release."
            )

        # Replace the target only after a complete and verified download.
        os.replace(temporary_path, target_path)
        return True

    finally:
        temporary_path.unlink(missing_ok=True)



def prepare_faster_rcnn_checkpoint() -> None:
    error_message = None
    with st.status("Downloading the Faster R-CNN checkpoint…", expanded=True) as status:
        progress = st.progress(0.0)
        try:
            download_checkpoint(FASTER_RCNN_ASSET, progress)
        except Exception as error:
            error_message = str(error)
        finally:
            progress.empty()
        status.update(
            label="Download failed" if error_message else "Faster R-CNN checkpoint ready",
            state="error" if error_message else "complete",
            expanded=False,
        )
    st.session_state.faster_checkpoint_error = error_message
    st.rerun()


def model_label(name):
    return MODELS[name]["label"]


def go_to(page_name):
    st.session_state.workspace_page = page_name


@dataclass
class DetectionRun:
    models: list[str]
    confidence: float
    results: dict[str, dict]
    errors: dict[str, str]


@dataclass
class ScanWorkspace:
    image: Image.Image | None = None
    name: str | None = None
    local_scan: tuple[str, str] | None = None
    error: str | None = None
    upload_version: int = 0
    models: list[str] | None = None
    confidence: int = 25
    run: DetectionRun | None = None


def clear_image(workspace: ScanWorkspace) -> None:
    workspace.image = None
    workspace.name = None
    workspace.local_scan = None
    workspace.error = None
    workspace.run = None


def read_scan(workspace: ScanWorkspace, source: Callable[[], Image.Image], name: str) -> None:
    try:
        workspace.image = source()
        workspace.name = name
    except (OSError, ValueError, Image.DecompressionBombError):
        logging.exception("Could not open selected baggage scan")
        workspace.error = "This scan could not be opened. Choose another image."


def read_upload(workspace: ScanWorkspace, scope: str, uploader_key: str) -> None:
    upload = st.session_state[uploader_key]
    clear_image(workspace)
    if upload is not None:
        read_scan(workspace, lambda: decode_scan(upload), upload.name)
        if scope == "inspect" and workspace.image is not None:
            st.session_state.inspect_scroll_target = "detection-settings"


def select_local_scan(workspace: ScanWorkspace, scope: str, group: str, filename: str) -> None:
    reset_scan_picker(workspace)
    read_scan(workspace, lambda: open_dataset_scan(DATASET_ROOT, group, filename), filename)
    if workspace.image is not None:
        workspace.local_scan = (group, filename)
        if scope == "inspect":
            st.session_state.inspect_scroll_target = "scan-viewer"


def reset_scan_picker(workspace: ScanWorkspace) -> None:
    clear_image(workspace)
    workspace.upload_version += 1


def save_gallery_filter(key: str, page_key: str) -> None:
    st.session_state[key] = st.session_state[f"{key}_widget"]
    st.session_state[page_key] = 1


def move_gallery_page(page_key: str, offset: int) -> None:
    st.session_state[page_key] += offset


@st.cache_data(ttl=60, max_entries=72, show_spinner=False)
def scan_thumbnail(root: Path, group: str, filename: str) -> bytes:
    return dataset_thumbnail(root, group, filename)


def display_scan_card(
    workspace: ScanWorkspace, scope: str, group: str, filename: str, number: int
) -> None:
    try:
        thumbnail = scan_thumbnail(DATASET_ROOT, group, filename)
    except (OSError, ValueError, Image.DecompressionBombError):
        logging.warning("Could not load scan thumbnail for %s", filename, exc_info=True)
        thumbnail = None

    with st.container(key=f"scan_card_{group}_{number}"):
        if thumbnail is not None:
            st.image(thumbnail, width="stretch")
        else:
            st.caption("Preview unavailable")
        st.caption(filename)
        selected = workspace.local_scan == (group, filename)
        st.button(
            f"Selected: {filename}" if selected else f"Select {filename}",
            key=f"{scope}_choose_scan_{group}_{filename}",
            on_click=select_local_scan,
            args=(workspace, scope, group, filename),
            disabled=selected or thumbnail is None,
            type="primary" if selected else "secondary",
            width="stretch",
        )


def display_scan_gallery(workspace: ScanWorkspace, scope: str) -> None:
    try:
        groups = list_dataset_scans(DATASET_ROOT)
    except OSError:
        logging.exception("Could not list local baggage scans")
        groups = {}

    group_key = f"{scope}_dataset_group"
    search_key = f"{scope}_dataset_search"
    page_key = f"{scope}_gallery_page"
    with st.container(border=True, key="scan_gallery"):
        st.subheader("Local dataset")
        display_upload_option(workspace, scope, bool(groups))
        if not groups:
            st.info("No local scans found in dataset/. You can upload a scan to get started.")
            return

        if st.session_state.get(group_key) not in groups:
            st.session_state[group_key] = next(iter(groups))
            st.session_state[page_key] = 1
        if st.session_state.get(f"{group_key}_widget") not in groups:
            st.session_state[f"{group_key}_widget"] = st.session_state[group_key]
        st.session_state.setdefault(f"{search_key}_widget", st.session_state.get(search_key, ""))
        group_filter, search = st.columns([2, 3])
        group = group_filter.selectbox(
            "Dataset group",
            list(groups),
            format_func=DATASET_GROUPS.__getitem__,
            key=f"{group_key}_widget",
            on_change=save_gallery_filter,
            args=(group_key, page_key),
        )
        query = search.text_input(
            "Search filenames",
            placeholder="Enter part of a filename",
            key=f"{search_key}_widget",
            on_change=save_gallery_filter,
            args=(search_key, page_key),
        ).strip().casefold()
        filenames = [name for name in groups[group] if query in name.casefold()]
        if not filenames:
            st.info("No scans match your search in this group.")
            return

        page_count = ceil(len(filenames) / SCANS_PER_PAGE)
        page = max(1, min(st.session_state[page_key], page_count))
        st.session_state[page_key] = page
        first = (page - 1) * SCANS_PER_PAGE
        visible = filenames[first:first + SCANS_PER_PAGE]

        with st.container(key="scan_pagination"):
            previous, progress, next_page = st.columns([1, 2, 1], vertical_alignment="center")
            previous.button(
                "Previous", on_click=move_gallery_page, args=(page_key, -1),
                disabled=page == 1, width="stretch",
            )
            progress.caption(
                f"{first + 1}–{first + len(visible)} of {len(filenames)} scans · Page {page} of {page_count}"
            )
            next_page.button(
                "Next", on_click=move_gallery_page, args=(page_key, 1),
                disabled=page == page_count, width="stretch",
            )

        with st.container(key="scan_thumbnail_grid"):
            for index, (column, filename) in enumerate(zip(st.columns(len(visible), gap="small"), visible)):
                with column:
                    display_scan_card(workspace, scope, group, filename, first + index + 1)


def display_upload_option(workspace: ScanWorkspace, scope: str, has_local_scans: bool) -> None:
    with st.expander("Upload a scan instead", expanded=not has_local_scans):
        uploader_key = f"{scope}_xray_upload_{workspace.upload_version}"
        st.file_uploader(
            "Upload a baggage X-ray",
            type=sorted(suffix[1:] for suffix in SCAN_SUFFIXES),
            key=uploader_key,
            on_change=read_upload,
            args=(workspace, scope, uploader_key),
        )


def run_detection(workspace: ScanWorkspace, selected_models: list[str], confidence: float, action: str) -> None:
    image = workspace.image
    if image is None:
        return
    results = {}
    errors = {}
    with st.status(f"Running {action}…", expanded=True) as status:
        for name in selected_models:
            st.write(f"Running {model_label(name)}…")
            try:
                results[name] = MODELS[name]["function"](name, image, confidence)
            except Exception as error:
                logging.exception("Inference failed for %s", name)
                errors[name] = str(error)
        status.update(
            label="Some models could not run" if errors else f"{action.capitalize()} complete",
            state="error" if errors else "complete",
            expanded=False,
        )
    workspace.run = DetectionRun(selected_models, confidence, results, errors)


def display_scan(workspace: ScanWorkspace) -> None:
    image = workspace.image
    if image is None:
        return

    results = workspace.run.results if workspace.run else {}
    with st.container(border=True, key="scan_preview"):
        title, navigation = st.columns([4, 1], vertical_alignment="center")
        with title:
            st.subheader("Scan viewer")
            st.text(f"{workspace.name or 'Selected scan'} · {image.width} × {image.height} px")
        navigation.markdown("[Back to local dataset](#local-dataset)")
        if results:
            # Open a result with visible detections when any model found objects.
            model_order = sorted(results, key=lambda name: results[name]["count"] == 0)
            tabs = st.tabs([*(model_label(name) for name in model_order), "Original"])
            for tab, name in zip(tabs[:-1], model_order):
                tab.image(results[name]["image"], width="stretch", output_format="PNG")
            tabs[-1].image(image, width="stretch", output_format="PNG")
        else:
            st.image(image, width="stretch", output_format="PNG")


def scroll_inspection_to_requested_section() -> None:
    target = st.session_state.pop("inspect_scroll_target", None)
    if target not in {"detection-settings", "scan-viewer"}:
        return

    components.html(
        f"""
        <script>
        requestAnimationFrame(() => requestAnimationFrame(() => {{
            window.parent.document.getElementById("{target}")?.scrollIntoView({{block: "start"}});
        }}));
        </script>
        """,
        height=0,
        width=0,
    )


def compare_inspection(workspace: ScanWorkspace, run: DetectionRun) -> None:
    st.session_state.compare_scan = replace(
        workspace, models=list(run.models), confidence=round(run.confidence * 100)
    )
    for key in ("compare_confidence", "compare_dataset_group_widget"):
        st.session_state.pop(key, None)
    if workspace.local_scan:
        st.session_state.compare_dataset_group = workspace.local_scan[0]
        st.session_state.compare_gallery_page = 1
    go_to("Compare")


def download_detections(detections: pd.DataFrame, filename: str) -> None:
    st.download_button(
        "Download detections (CSV)",
        detections[DETECTION_EXPORT_COLUMNS].to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        on_click="ignore",
        help="The CSV stores confidence as a score from 0 to 1, and box coordinates in pixels.",
    )


def display_results(workspace: ScanWorkspace, last_run: DetectionRun) -> None:
    results = last_run.results
    with st.container(border=True, key="inspection_results"):
        details, action = st.columns([3, 2], vertical_alignment="center")
        details.subheader("Detection results")
        if len(results) > 1:
            action.button(
                "Compare model results",
                on_click=compare_inspection,
                args=(workspace, last_run),
                use_container_width=True,
            )
        if last_run:
            st.caption(f"Minimum confidence for this run · {last_run.confidence:.0%}")

        summary = pd.DataFrame(
            [
                {
                    "Model": model_label(name),
                    "Detections": result["count"],
                    "Inference (s)": result["inference_time"],
                }
                for name, result in results.items()
            ],
        )
        st.dataframe(
            summary,
            column_config={"Inference (s)": st.column_config.NumberColumn(format="%.3f")},
            use_container_width=True,
            hide_index=True,
        )

        tables = [
            result["detections"].assign(Model=model_label(name))
            for name, result in results.items()
            if result["count"]
        ]
        if not tables:
            st.info("No detections met the confidence threshold.")
            return

        detections = pd.concat(tables, ignore_index=True)
        detections = detections[DETECTION_EXPORT_COLUMNS].sort_values("Confidence", ascending=False)
        st.dataframe(
            detections.assign(Confidence=detections["Confidence"] * 100),
            column_config={
                "Confidence": st.column_config.NumberColumn("Confidence (%)", format="%.1f"),
            },
            use_container_width=True,
            hide_index=True,
        )
        download_detections(detections, "xray-detections.csv")


def save_detection_setting(workspace: ScanWorkspace, attribute: str, key: str) -> None:
    setattr(workspace, attribute, st.session_state[key])


def display_confidence_setting(workspace: ScanWorkspace, scope: str) -> float:
    key = f"{scope}_confidence"
    confidence = st.slider(
        "Minimum confidence",
        min_value=5,
        max_value=95,
        value=workspace.confidence,
        step=5,
        format="%d%%",
        key=key,
        on_change=save_detection_setting,
        args=(workspace, "confidence", key),
        help="Only predictions at or above this score appear in the results.",
    )
    return confidence / 100


def display_inspection_models(workspace: ScanWorkspace) -> list[str]:
    key = "inspect_models"
    models = workspace.models if workspace.models is not None else list(MODELS)
    return st.multiselect(
        "Detection models",
        options=AVAILABLE_MODELS,
        default=[name for name in models if name in AVAILABLE_MODELS],
        format_func=model_label,
        key=key,
        on_change=save_detection_setting,
        args=(workspace, "models", key),
        placeholder="Choose at least one model",
        disabled=not AVAILABLE_MODELS,
    )


def display_run_feedback(
    run: DetectionRun | None, models: list[str], confidence: float, action: str
) -> None:
    if not run:
        return
    if set(run.models) != set(models) or run.confidence != confidence:
        st.info(f"Settings changed. Run {action} again to update these results.")
    for name, error in run.errors.items():
        st.error(f"{model_label(name)} could not analyze the scan. Try running it again.")
        with st.expander(f"{model_label(name)} error details"):
            st.text(error)


def display_scan_feedback(workspace: ScanWorkspace, scope: str) -> None:
    if workspace.error:
        st.error(workspace.error)
    if workspace.image is not None or workspace.error:
        st.button("Clear scan", key=f"{scope}_clear", on_click=reset_scan_picker, args=(workspace,))


def display_inspection():
    workspace = st.session_state.inspect_scan
    st.markdown('<div class="eyebrow">Inspection workspace</div>', unsafe_allow_html=True)
    st.title("Inspect a baggage scan")
    st.markdown(
        '<p class="intro">Browse local HUMS scans and choose one to inspect.</p>',
        unsafe_allow_html=True,
    )

    display_scan_gallery(workspace, "inspect")
    with st.container(border=True, key="inspection_controls"):
        st.subheader("Detection settings")
        settings, actions = st.columns([3, 1], gap="large", vertical_alignment="center")
        with settings:
            models = display_inspection_models(workspace)
            confidence = display_confidence_setting(workspace, "inspect")
        with actions:
            if st.button(
                "Run inspection",
                type="primary",
                width="stretch",
                disabled=workspace.image is None or not models,
            ):
                run_detection(workspace, models, confidence, "inspection")
                if workspace.run and workspace.run.results:
                    st.session_state.inspect_scroll_target = "scan-viewer"
            display_scan_feedback(workspace, "inspect")

        if not AVAILABLE_MODELS:
            st.warning("Download a model checkpoint to run an inspection. Scan previews are available now.")
            st.button("Set up models", on_click=go_to, args=("Models",))
        elif workspace.image is None:
            st.caption("Select a thumbnail to enable inspection.")
        elif not models:
            st.caption("Choose a model to enable inspection.")

    display_run_feedback(workspace.run, models, confidence, "inspection")
    display_scan(workspace)
    if workspace.run and workspace.run.results:
        display_results(workspace, workspace.run)
    scroll_inspection_to_requested_section()


def display_comparison_controls(workspace: ScanWorkspace) -> tuple[list[str], float]:
    with st.container(border=True, key="comparison_controls"):
        st.subheader("Comparison settings")
        models = list(MODELS)
        st.caption("YOLOv8 Large and Faster R-CNN run on the same scan.")
        confidence = display_confidence_setting(workspace, "compare")
        if workspace.name:
            st.text(workspace.name)
        display_scan_feedback(workspace, "compare")
        if st.button(
            "Run comparison",
            type="primary",
            disabled=workspace.image is None or len(AVAILABLE_MODELS) < len(models),
        ):
            run_detection(workspace, models, confidence, "comparison")

        if len(AVAILABLE_MODELS) < len(models):
            st.info("Both model checkpoints are required to run a comparison.")
            st.button("Set up models", on_click=go_to, args=("Models",))
        elif workspace.image is None:
            st.caption("Choose a local scan or upload an image to enable comparison.")
        with st.expander("Choose a scan" if workspace.image is None else "Change scan", expanded=workspace.image is None):
            display_scan_gallery(workspace, "compare")
    return models, confidence


def display_model_guide():
    st.title("Detection models")
    st.markdown(
        '<p class="intro">YOLOv8 Large and Faster R-CNN were trained on baggage X-rays and run on the CPU.</p>',
        unsafe_allow_html=True,
    )
    unavailable_messages = {
        "missing": "Checkpoint missing.",
        "empty": "The checkpoint file is empty.",
        "pointer": "This file is a Git LFS pointer. Download the full checkpoint or run `git lfs pull` from your clone.",
        "unreadable": "The checkpoint cannot be read. Check its permissions or replace it with a fresh download.",
    }
    cards = st.columns(2, gap="large")
    for card, config in zip(cards, MODELS.values()):
        with card:
            with st.container(border=True, key=config["card_key"]):
                st.subheader(config["label"])
                st.write(config["description"])
                st.caption(config["vocabulary"])
                path = config["path"]
                if path is None:
                    placement = config["placement"]
                    state = checkpoint_state(PROJECT_DIR.parent / placement)
                    st.warning(unavailable_messages.get(state, "Checkpoint unavailable."))
                    st.caption(f"Save the full checkpoint as `{placement.as_posix()}` from the project root.")
                    st.link_button(
                        f"Download {placement.name} from GitHub",
                        f"{CHECKPOINT_DOWNLOAD_BASE}/{placement.as_posix()}",
                    )
                else:
                    st.success("Checkpoint available")
                    st.caption(f"Checkpoint file · {path.name}")

    if FASTER_RCNN_MODEL_NAME not in AVAILABLE_MODELS:
        if st.button("Download Faster R-CNN checkpoint", type="primary"):
            prepare_faster_rcnn_checkpoint()
        if error := st.session_state.get("faster_checkpoint_error"):
            st.error("Faster R-CNN download failed. Check the connection and retry.")
            with st.expander("Faster R-CNN download details"):
                st.text(error)
    if len(AVAILABLE_MODELS) < len(MODELS):
        st.button("Recheck checkpoints", help="Check availability after saving the downloaded files.")
    st.button("Open inspection", on_click=go_to, args=("Inspect",))


AVAILABLE_MODELS = [name for name, config in MODELS.items() if config["path"] is not None]
for key in ("inspect_scan", "compare_scan"):
    workspace = st.session_state.setdefault(key, ScanWorkspace())
    if workspace.models is not None:
        workspace.models = [name for name in workspace.models if name in MODELS] or None
    if workspace.run is not None and any(name not in MODELS for name in workspace.run.models):
        workspace.run = None

with st.sidebar:
    st.markdown(
        '<div class="brand"><span>Baggage X-ray</span><strong>Scan workspace</strong></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Workspace", ["Inspect", "Compare", "Models", "Training"], key="workspace_page")
    st.divider()
    st.markdown("**Model availability**")
    st.caption(
        f"{len(AVAILABLE_MODELS)} of {len(MODELS)} checkpoints available · CPU inference"
    )
    for name in MODELS:
        status = "Available" if name in AVAILABLE_MODELS else "Missing"
        st.caption(f"{model_label(name)} · {status}")
    st.caption("Research prototype")

# Streamlit keeps the scroll position when a radio widget changes the active page.
if st.session_state.get("previous_workspace_page") != page:
    st.session_state.previous_workspace_page = page
    components.html(
        """
        <script>
        requestAnimationFrame(() => requestAnimationFrame(() => {
            window.parent.document.querySelector('[data-testid="stMain"]')?.scrollTo(0, 0);
        }));
        </script>
        """,
        height=0,
        width=0,
    )

if page == "Inspect":
    display_inspection()


elif page == "Compare":

    st.title("Compare model results")
    st.write("Compare YOLOv8 Large and Faster R-CNN detections, confidence scores, and inference times.")

    workspace = st.session_state.compare_scan
    models, confidence = display_comparison_controls(workspace)
    source_image = workspace.image
    last_run = workspace.run
    display_run_feedback(last_run, models, confidence, "comparison")
    if source_image is not None and last_run and last_run.results:
        results = last_run.results
        image_width, image_height = source_image.size
        prepared = {}
        summaries = []
        for model_name, result in results.items():
            frame = prepare_detection_frame(result, image_width, image_height)
            prepared[model_label(model_name)] = frame
            summaries.append(
                summarize_detections(
                    model_label(model_name),
                    result,
                    frame,
                    image_width,
                    image_height
                )
            )

        summary_df = pd.DataFrame(summaries)
        color_map = {
            model_label(name): MODELS[name]["color"] for name in results
        }
        all_detections = []
        for model_name, frame in prepared.items():
            if not frame.empty:
                model_frame = frame.copy()
                model_frame["Model"] = model_name
                all_detections.append(model_frame)
        combined_df = pd.concat(all_detections, ignore_index=True) if all_detections else pd.DataFrame()

        threshold = f" · {last_run.confidence:.0%} minimum confidence" if last_run else ""
        st.caption(f"{image_width} × {image_height} pixels{threshold}")
        comparison_pair = tuple(results)
        if len(results) == 1:
            st.info("One model returned results. Box agreement requires two successful results.")
        else:
            with st.container(key="comparison_predictions"):
                with st.expander("View paired predictions", expanded=True):
                    for name, column in zip(comparison_pair, st.columns(2)):
                        with column:
                            st.markdown(f"**{model_label(name)}**")
                            st.caption(MODELS[name]["vocabulary"])
                            st.image(results[name]["image"], use_container_width=True)

        st.subheader("At a glance")
        overview_columns = ["Model", "Detections", "Inference Time (s)", "Mean Confidence"]
        overview = summary_df[overview_columns].copy()
        overview["Mean Confidence"] = overview["Mean Confidence"].where(
            overview["Detections"].gt(0)
        ).mul(100)
        st.dataframe(
            overview,
            column_config={
                "Inference Time (s)": st.column_config.NumberColumn("Inference (s)", format="%.3f"),
                "Mean Confidence": st.column_config.NumberColumn("Mean confidence (%)", format="%.1f"),
            },
            use_container_width=True,
            hide_index=True,
        )
        st.caption("These summaries are for one scan. Confidence is the model's prediction score.")
        if combined_df.empty:
            st.info("No detections to export for this comparison.")
        else:
            download_detections(combined_df, "xray-comparison-detections.csv")
        with st.expander("All comparison metrics"):
            st.dataframe(summary_df.round(4), use_container_width=True, hide_index=True)

        tab_overview, tab_confidence, tab_geometry, tab_spatial, tab_agreement = st.tabs([
            "Overview",
            "Confidence",
            "Bounding Boxes",
            "Spatial Analysis",
            "Model Agreement"
        ])

        # ----------------------------------------------------
        # TAB 1 — OVERVIEW
        # ----------------------------------------------------
        with tab_overview:
            st.markdown("### Detection volume and computational cost")
            left, right = st.columns(2)

            with left:
                fig = px.bar(
                    summary_df,
                    x="Model",
                    y="Detections",
                    color="Model",
                    color_discrete_map=color_map,
                    text="Detections",
                    title="Detection Count",
                    hover_data=["Mean Confidence", "Grid Occupancy (%)"]
                )
                fig.update_traces(textposition="outside", marker_line_width=0)
                style_analytics_figure(fig)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with right:
                fig = px.bar(
                    summary_df,
                    x="Model",
                    y="Inference Time (s)",
                    color="Model",
                    color_discrete_map=color_map,
                    text="Inference Time (s)",
                    title="Inference Latency",
                    hover_data=["Detections", "Detections per Second (image-level)"]
                )
                fig.update_traces(texttemplate="%{text:.3f} s", textposition="outside", marker_line_width=0)
                style_analytics_figure(fig)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            fig = px.bar(
                summary_df,
                x="Model",
                y="Detections per Second (image-level)",
                color="Model",
                color_discrete_map=color_map,
                text="Detections per Second (image-level)",
                title="Detections per Second on This Image",
                hover_data=["Inference Time (s)", "Detections"]
            )
            fig.update_traces(
                texttemplate="%{text:.2f}",
                textposition="outside",
                marker_line_width=0
            )
            style_analytics_figure(fig)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            # Full-width scatter plot gives the two model markers more room.
            # Labels are intentionally removed from the markers; model names
            # are shown in the white legend and exact values remain on hover.
            fig = px.scatter(
                summary_df,
                x="Inference Time (s)",
                y="Detections",
                color="Model",
                color_discrete_map=color_map,
                title="Detection Count vs. Inference Time",
                hover_data={
                    "Model": True,
                    "Inference Time (s)": ":.4f",
                    "Detections": True,
                    "Mean Confidence": ":.1%",
                    "Mean Box Area (% image)": ":.3f"
                }
            )
            fig.update_traces(
                marker=dict(size=17, line=dict(width=1.5, color="#FFFFFF")),
                selector=dict(mode="markers")
            )
            style_analytics_figure(fig, height=470)
            fig.update_layout(
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#FFFFFF", family="Inter", size=12)
                ),
                margin=dict(l=55, r=35, t=90, b=60)
            )
            st.plotly_chart(fig, use_container_width=True)

            st.info(
                "The detections-per-second value is detections divided by the measured "
                "single-image latency. It is not a sustained video FPS benchmark."
            )

            if len(summary_df) == 2:
                first, second = summary_df.iloc[0], summary_df.iloc[1]
                latency_a = float(first["Inference Time (s)"])
                latency_b = float(second["Inference Time (s)"])
                if min(latency_a, latency_b) > 0:
                    faster_name = first["Model"] if latency_a < latency_b else second["Model"]
                    speed_ratio = max(latency_a, latency_b) / min(latency_a, latency_b)
                    st.markdown(
                        f"**Latency comparison:** {faster_name} completed inference "
                        f"{speed_ratio:.2f}× faster on this input image."
                    )

        # ----------------------------------------------------
        # TAB 2 — CONFIDENCE ANALYSIS
        # ----------------------------------------------------
        with tab_confidence:
            st.markdown("### Confidence distribution")
            if combined_df.empty:
                st.info("No model returned detections for this image; confidence distributions are unavailable.")
            else:
                left, right = st.columns(2)
                with left:
                    fig = px.box(
                        combined_df,
                        x="Model",
                        y="Confidence",
                        color="Model",
                        color_discrete_map=color_map,
                        points="all",
                        title="Confidence Score Spread"
                    )
                    fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
                    style_analytics_figure(fig)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    fig = px.histogram(
                        combined_df,
                        x="Confidence",
                        color="Model",
                        color_discrete_map=color_map,
                        barmode="overlay",
                        opacity=0.72,
                        nbins=20,
                        histnorm="probability density",
                        title="Confidence Density Distribution"
                    )
                    fig.update_xaxes(tickformat=".0%", range=[0, 1])
                    style_analytics_figure(fig)
                    st.plotly_chart(fig, use_container_width=True)

                fig = px.scatter(
                    combined_df,
                    x="Area (% image)",
                    y="Confidence",
                    color="Model",
                    color_discrete_map=color_map,
                    symbol="Model",
                    hover_data=["Class", "Box Width (px)", "Box Height (px)"],
                    title="Confidence vs. Relative Bounding-Box Area"
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1.05])
                style_analytics_figure(fig, height=430)
                st.plotly_chart(fig, use_container_width=True)

                confidence_class = (
                    combined_df.groupby(["Model", "Class"], as_index=False)
                    .agg(Mean_Confidence=("Confidence", "mean"), Count=("Confidence", "size"))
                )
                if not confidence_class.empty:
                    fig = px.bar(
                        confidence_class,
                        x="Class",
                        y="Mean_Confidence",
                        color="Model",
                        barmode="group",
                        color_discrete_map=color_map,
                        text="Count",
                        title="Mean Confidence by Class ID",
                        hover_data={"Count": True, "Mean_Confidence": ":.3f"}
                    )
                    fig.update_yaxes(tickformat=".0%", range=[0, 1.05], title="Mean confidence")
                    fig.update_traces(texttemplate="n=%{text}", textposition="outside")
                    style_analytics_figure(fig)
                    st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Mean confidence, median confidence and confidence dispersion describe "
                "the score distribution. A high score does not prove that a detection is correct."
            )

        # ----------------------------------------------------
        # TAB 3 — BOUNDING-BOX GEOMETRY
        # ----------------------------------------------------
        with tab_geometry:
            st.markdown("### Bounding-box geometry")
            if combined_df.empty:
                st.info("Bounding-box statistics are unavailable because no detections were returned.")
            else:
                left, right = st.columns(2)
                with left:
                    fig = px.histogram(
                        combined_df,
                        x="Area (% image)",
                        color="Model",
                        color_discrete_map=color_map,
                        barmode="overlay",
                        opacity=0.68,
                        nbins=24,
                        title="Bounding-Box Area Distribution"
                    )
                    fig.update_xaxes(title="Area relative to image (%)")
                    style_analytics_figure(fig)
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    fig = px.box(
                        combined_df,
                        x="Model",
                        y="Aspect Ratio",
                        color="Model",
                        color_discrete_map=color_map,
                        points="all",
                        title="Bounding-Box Aspect Ratio"
                    )
                    style_analytics_figure(fig)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                fig = px.scatter(
                    combined_df,
                    x="Box Width (px)",
                    y="Box Height (px)",
                    color="Model",
                    color_discrete_map=color_map,
                    size="Confidence",
                    size_max=24,
                    symbol="Model",
                    hover_data=["Class", "Confidence", "Area (% image)", "Aspect Ratio"],
                    title="Bounding-Box Width vs. Height"
                )
                style_analytics_figure(fig, height=440)
                st.plotly_chart(fig, use_container_width=True)

                area_summary = (
                    combined_df.groupby("Model", as_index=False)
                    .agg(
                        Mean_Area=("Area (% image)", "mean"),
                        Median_Area=("Area (% image)", "median"),
                        Total_Area=("Area (% image)", "sum")
                    )
                )
                area_long = area_summary.melt(
                    id_vars="Model",
                    value_vars=["Mean_Area", "Median_Area", "Total_Area"],
                    var_name="Area Statistic",
                    value_name="Area (% image)"
                )
                fig = px.bar(
                    area_long,
                    x="Model",
                    y="Area (% image)",
                    color="Area Statistic",
                    barmode="group",
                    title="Mean, Median and Aggregate Box Area",
                    color_discrete_sequence=["#35D6D0", "#579BFF", "#A78BFA"]
                )
                style_analytics_figure(fig)
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Aggregate box area is the sum of individual rectangle areas divided by image area. "
                "Overlapping boxes are counted more than once, so this value can exceed 100%."
            )

        # ----------------------------------------------------
        # TAB 4 — SPATIAL ANALYSIS
        # ----------------------------------------------------
        with tab_spatial:
            st.markdown("### Spatial distribution of detections")
            if combined_df.empty:
                st.info("Spatial analysis is unavailable because no detections were returned.")
            else:
                left, right = st.columns(2)
                with left:
                    fig = px.scatter(
                        combined_df,
                        x="Center X (%)",
                        y="Center Y (%)",
                        color="Model",
                        color_discrete_map=color_map,
                        size="Area (% image)",
                        size_max=30,
                        symbol="Model",
                        hover_data=["Class", "Confidence", "Center Offset (% diagonal)"],
                        title="Normalized Detection Centers"
                    )
                    fig.update_xaxes(range=[0, 100], title="Horizontal image position (%)")
                    fig.update_yaxes(range=[100, 0], title="Vertical image position (%)")
                    style_analytics_figure(fig)
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    fig = px.histogram(
                        combined_df,
                        x="Center Offset (% diagonal)",
                        color="Model",
                        color_discrete_map=color_map,
                        barmode="overlay",
                        opacity=0.68,
                        nbins=20,
                        title="Distance from Image Center"
                    )
                    fig.update_xaxes(title="Distance (% of image diagonal)")
                    style_analytics_figure(fig)
                    st.plotly_chart(fig, use_container_width=True)

                heatmap_columns = st.columns(len(prepared))
                for index, (model_name, frame) in enumerate(prepared.items()):
                    with heatmap_columns[index]:
                        st.markdown(f"**{model_name} — 4×4 density grid**")
                        if frame.empty:
                            st.info("No detections")
                        else:
                            heatmap, _, _ = np.histogram2d(
                                frame["Center Y (%)"],
                                frame["Center X (%)"],
                                bins=4,
                                range=[[0, 100], [0, 100]]
                            )
                            fig = go.Figure(
                                data=go.Heatmap(
                                    z=heatmap,
                                    colorscale=[[0, "#10243A"], [0.35, "#167C91"], [1, "#35D6D0"]],
                                    showscale=True,
                                    colorbar=dict(title="Count", tickfont=dict(color="#EAF2FF"))
                                )
                            )
                            fig.update_layout(
                                xaxis=dict(title="Image X", tickvals=[0, 1, 2, 3], ticktext=["0–25", "25–50", "50–75", "75–100"]),
                                yaxis=dict(title="Image Y", tickvals=[0, 1, 2, 3], ticktext=["0–25", "25–50", "50–75", "75–100"], autorange="reversed"),
                            )
                            style_analytics_figure(fig, height=330)
                            st.plotly_chart(fig, use_container_width=True)

                st.caption(
                    "Grid occupancy is the percentage of 16 equal image regions containing at least one detection center. "
                    "Center offset is normalized by the image diagonal; neither statistic measures correctness."
                )

        # ----------------------------------------------------
        # TAB 5 — MODEL AGREEMENT
        # ----------------------------------------------------
        with tab_agreement:
            st.markdown("### Agreement between model predictions")
            if len(comparison_pair) != 2:
                st.info("Run at least two models on the same scan to calculate box-level agreement.")
            else:
                iou_threshold = st.slider(
                    "IoU threshold",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.50,
                    step=0.05,
                    format="%.2f",
                    key="compare_iou_threshold",
                    help="Minimum box overlap for a match using the current predictions.",
                )
                model_names = [model_label(name) for name in comparison_pair]
                frame_a = prepared[model_names[0]]
                frame_b = prepared[model_names[1]]
                matches, unmatched = match_model_boxes(frame_a, frame_b, iou_threshold=iou_threshold)

                matched_count = len(matches)
                max_count = max(len(frame_a), len(frame_b))
                agreement_rate = matched_count / max_count * 100.0 if max_count else 0.0
                mean_matched_iou = float(np.mean([item["IoU"] for item in matches])) if matches else 0.0

                a1, a2, a3 = st.columns(3)
                a1.metric("Matched box pairs", matched_count)
                a2.metric("Agreement coverage", f"{agreement_rate:.1f}%")
                a3.metric("Mean IoU of matches", f"{mean_matched_iou:.3f}")

                st.write(
                    "Boxes are matched one-to-one using descending Intersection over Union (IoU). "
                    "Agreement coverage = matched pairs / max(number of detections from either model). "
                    "The match uses box coordinates. Models may use different class vocabularies."
                )

                left, right = st.columns(2)
                with left:
                    unmatched_df = pd.DataFrame(unmatched)
                    unmatched_df["Model"] = [model_names[0], model_names[1]]
                    fig = px.bar(
                        unmatched_df,
                        x="Model",
                        y="Unmatched detections",
                        color="Model",
                        color_discrete_map=color_map,
                        text="Unmatched detections",
                        title="Unmatched Detections"
                    )
                    fig.update_traces(textposition="outside")
                    style_analytics_figure(fig)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

                with right:
                    if matches:
                        match_df = pd.DataFrame(matches)
                        fig = px.bar(
                            match_df,
                            x="Model A detection",
                            y="IoU",
                            color="IoU",
                            color_continuous_scale=[[0, "#287FC4"], [1, "#35D6D0"]],
                            range_color=[0, 1],
                            text="IoU",
                            title="IoU of Matched Detection Pairs",
                            hover_data=["Model B detection", "Confidence A", "Confidence B"]
                        )
                        fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
                        fig.update_yaxes(range=[0, 1.08])
                        style_analytics_figure(fig)
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info(f"No detection pairs reached IoU ≥ {iou_threshold:.2f}.")

                if matches:
                    st.markdown("#### Matched detection pairs")
                    match_table = pd.DataFrame(matches).copy()
                    match_table["IoU"] = match_table["IoU"].map(lambda value: f"{value:.3f}")
                    match_table["Confidence A"] = match_table["Confidence A"].map(lambda value: f"{value:.1%}")
                    match_table["Confidence B"] = match_table["Confidence B"].map(lambda value: f"{value:.1%}")
                    st.dataframe(match_table, use_container_width=True, hide_index=True)

                st.info(
                    "Agreement is not accuracy: two models can agree and both be wrong, or disagree even when one is correct. "
                    "This class-agnostic overlap test only measures geometric similarity between their predicted boxes."
                )

        # ----------------------------------------------------
        # METRIC DEFINITIONS
        # ----------------------------------------------------
        with st.expander("Mathematical definitions and interpretation"):
            st.markdown(
                r"""
                **Descriptive metrics used in this dashboard**

                - **Mean confidence:** $\bar c = \frac{1}{N}\sum_{i=1}^{N} c_i$.
                - **Confidence standard deviation:** $\sigma_c = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(c_i-\bar c)^2}$.
                - **Relative box area:** $A_i^{rel}=\frac{(x_{2i}-x_{1i})(y_{2i}-y_{1i})}{WH}\times100\%$.
                - **Aspect ratio:** $r_i=\frac{x_{2i}-x_{1i}}{y_{2i}-y_{1i}}$.
                - **Center offset:** distance between a box center and image center, divided by the image diagonal.
                - **Grid occupancy:** number of occupied cells in a 4×4 image grid divided by 16.
                - **Class entropy:** $H=-\sum_k p_k\log_2 p_k$, describing the diversity of predicted class IDs.
                - **Intersection over Union:** $\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|}$.

                **Important limitation:** these indicators characterize the detections generated on one image. They do not measure correctness.
                Precision, Recall, F1-score and mAP require ground-truth bounding-box annotations and cannot be calculated from predictions alone.
                Class entropy is calculated from predicted numeric class IDs; it should not be interpreted as a semantic cross-model comparison unless the class-ID mappings are identical.
                """
            )




elif page == "Models":
    display_model_guide()


elif page == "Training":
    display_training()
