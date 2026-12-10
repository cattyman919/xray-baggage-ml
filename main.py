import hashlib
import os
import urllib.request
import urllib.error
from pathlib import Path
from io import BytesIO

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from PIL import Image

from engines.yolo_models import (
    MODEL_NAME as YOLO_MODEL_NAME,
    run_yolo_inference
)

from engines.faster_rcnn import (
    MODEL_NAME as FASTER_RCNN_MODEL_NAME,
    run_faster_rcnn_inference
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="X-Ray Inspection",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PATHS AND MODEL CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

YOLO_MODEL_PATH = PROJECT_DIR / "models" / "yolov8_xray_best.pt"
FASTER_RCNN_MODEL_PATH = PROJECT_DIR / "models" / "fasterrcnn_xray_baggage.pth"

MODELS = {
    YOLO_MODEL_NAME: {
        "path": YOLO_MODEL_PATH,
        "architecture": "YOLOv8",
        "function": run_yolo_inference,
        "checkpoint": "yolov8_xray_best.pt",
        "classes": 5
    },
    FASTER_RCNN_MODEL_NAME: {
        "path": FASTER_RCNN_MODEL_PATH,
        "architecture": "Faster R-CNN ResNet50-FPN",
        "function": run_faster_rcnn_inference,
        "checkpoint": "fasterrcnn_xray_baggage.pth",
        "classes": 5
    }
}



# ============================================================
# CUSTOM DARK UI
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --bg-main: #080f1c;
        --bg-secondary: #0d1929;
        --bg-card: #111f32;
        --bg-card-hover: #162840;
        --border: rgba(148, 183, 210, 0.13);
        --text-main: #e8f1fa;
        --text-secondary: #91a6bb;
        --text-muted: #60758b;
        --cyan: #35d6d0;
        --blue: #579bff;
        --green: #42d6a4;
        --red: #ff6b7a;
    }

    /* Main background */

    .stApp {
        background:
            radial-gradient(
                ellipse at 12% 0%,
                rgba(31, 105, 150, 0.18),
                transparent 38%
            ),
            radial-gradient(
                ellipse at 90% 15%,
                rgba(28, 163, 153, 0.10),
                transparent 32%
            ),
            var(--bg-main);
        background-attachment: fixed;
        color: var(--text-main);
        font-family: 'Inter', sans-serif;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main content */

    .block-container {
        max-width: 1500px;
        padding-top: 2.2rem;
        padding-bottom: 4rem;
    }

    /* Headings */

    h1, h2, h3, h4 {
        color: var(--text-main) !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: -0.5px;
    }

    h1 {
        font-size: 2.15rem !important;
        font-weight: 800 !important;
    }

    h2 {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }

    h3 {
        font-size: 1.15rem !important;
        font-weight: 700 !important;
    }

    p, label, li {
        color: var(--text-secondary);
    }

    /* Custom title */

    .main-title {
        font-size: 2.65rem;
        line-height: 1.2;
        font-weight: 800;
        letter-spacing: -1.5px;
        color: #edf7ff;
        margin-bottom: 0.5rem;
    }

    .main-title span {
        background: linear-gradient(90deg, #39d9d0, #579bff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .subtitle {
        color: var(--text-secondary);
        font-size: 1rem;
        margin-bottom: 2rem;
    }

    .eyebrow {
        color: var(--cyan);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 0.7rem;
    }

    /* Sidebar */

    section[data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #0d1b2c 0%,
            #091321 100%
        );
        border-right: 1px solid var(--border);
    }

    section[data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #edf7ff !important;
    }

    section[data-testid="stSidebar"] p {
        color: var(--text-secondary);
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #b7c9da !important;
        font-weight: 500;
    }

    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.35rem;
    }

    /* Metrics */

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            rgba(20, 43, 65, 0.96),
            rgba(14, 30, 48, 0.96)
        );
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.14);
    }

    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        color: #e9f7ff !important;
        font-weight: 800 !important;
    }

    [data-testid="stMetricDelta"] {
        color: var(--green) !important;
    }

    /* Buttons */

    .stButton > button {
        background: linear-gradient(
            100deg,
            #168f9c,
            #287fc4
        );
        color: #ffffff !important;
        border: 1px solid rgba(95, 220, 220, 0.35);
        border-radius: 10px;
        min-height: 2.8rem;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        letter-spacing: 0.2px;
        transition: all 0.2s ease;
        box-shadow: 0 5px 18px rgba(25, 143, 166, 0.18);
    }

    .stButton > button:hover {
        background: linear-gradient(
            100deg,
            #20aeb0,
            #398fe0
        );
        border-color: var(--cyan);
        box-shadow: 0 7px 25px rgba(36, 193, 195, 0.25);
        transform: translateY(-1px);
    }

    .stButton > button:active {
        transform: translateY(0);
    }

    /* Inputs */

    .stTextInput input,
    .stNumberInput input,
    .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background-color: #12243a !important;
        color: var(--text-main) !important;
        border-color: var(--border) !important;
        border-radius: 9px !important;
    }

    div[data-baseweb="popover"] {
        background-color: #14263c !important;
    }

    div[data-baseweb="menu"] {
        background-color: #14263c !important;
    }

    div[data-baseweb="menu"] * {
        color: var(--text-main) !important;
    }

    /* Slider */

    [data-testid="stSlider"] label {
        color: var(--text-secondary) !important;
        font-weight: 600;
    }

    [data-testid="stSlider"] [role="slider"] {
        background-color: var(--cyan) !important;
    }

    /* File uploader */

    [data-testid="stFileUploader"] {
        background: rgba(17, 36, 57, 0.7);
        border: 1px dashed rgba(53, 214, 208, 0.45);
        border-radius: 14px;
        padding: 0.8rem;
    }

    [data-testid="stFileUploader"] section {
        background: transparent !important;
        border: none !important;
    }

    [data-testid="stFileUploader"] button {
        background: #19344c !important;
        color: #dff8fa !important;
        border: 1px solid rgba(53, 214, 208, 0.3) !important;
        border-radius: 8px !important;
    }

    /* Dataframes */

    [data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 11px;
        overflow: hidden;
    }

    /* Alerts */

    [data-testid="stAlert"] {
        background: rgba(20, 44, 66, 0.8);
        border: 1px solid var(--border);
        border-radius: 11px;
        color: var(--text-main);
    }

    /* Images */

    [data-testid="stImage"] img {
        border-radius: 12px;
        border: 1px solid var(--border);
    }

    /* Dividers */

    hr {
        border-color: rgba(148, 183, 210, 0.13) !important;
        margin-top: 1.7rem !important;
        margin-bottom: 1.7rem !important;
    }

    /* Progress bar */

    [data-testid="stProgressBar"] > div > div > div {
        background: linear-gradient(
            90deg,
            #28c6bc,
            #438fe5
        );
    }

    /* Captions */

    .stCaption, [data-testid="stCaptionContainer"] {
        color: var(--text-muted) !important;
    }

    /* Expander */

    [data-testid="stExpander"] {
        background: rgba(17, 36, 57, 0.65);
        border: 1px solid var(--border);
        border-radius: 11px;
    }

    /* Selection color */

    ::selection {
        background: rgba(53, 214, 208, 0.3);
        color: white;
    }

    /* Scrollbar */

    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #091321;
    }

    ::-webkit-scrollbar-thumb {
        background: #29445c;
        border-radius: 8px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #35a9aa;
    }

    /* Completely remove Streamlit's top header */

    header[data-testid="stHeader"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
        min-height: 0 !important;
        padding: 0 !important;
        margin: 0 !important;
        border: none !important;
        box-shadow: none !important;
    }

    /* Remove the decorative top strip */

    div[data-testid="stDecoration"] {
        display: none !important;
        visibility: hidden !important;
        height: 0 !important;
    }

    /* Remove leftover top spacing */

    section.main > div.block-container {
        padding-top: 1.5rem !important;
    }

    /* ==========================================
       GLOBAL HIGH-CONTRAST TEXT
       ========================================== */

    /* Main application text */

    .stApp,
    .stApp .main,
    .stApp [data-testid="stAppViewContainer"] {
        color: #F1F6FF !important;
    }

    /* Headings */

    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp h5,
    .stApp h6 {
        color: #FFFFFF !important;
    }

    /* Markdown and ordinary text */

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown span,
    .stMarkdown strong,
    .stMarkdown em,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span {
        color: #EAF2FF !important;
    }

    /* Links */

    .stApp a {
        color: #55DED8 !important;
    }

    /* Captions and secondary labels */

    .stCaption,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    label,
    legend {
        color: #D5E2F2 !important;
    }

    /* Sidebar */

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #EAF2FF !important;
    }

    /* Buttons — all pages */

    .stButton > button,
    .stDownloadButton > button,
    .stFormSubmitButton > button {
        background: #1D3855 !important;
        color: #FFFFFF !important;
        border: 1px solid #35D6D0 !important;
        border-radius: 8px !important;
    }

    .stButton > button *,
    .stDownloadButton > button *,
    .stFormSubmitButton > button * {
        color: #FFFFFF !important;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #285070 !important;
        border-color: #65F0E8 !important;
        color: #FFFFFF !important;
    }

    .stButton > button:disabled,
    .stDownloadButton > button:disabled {
        background: #26384D !important;
        color: #C5D2E2 !important;
        border-color: #52677F !important;
    }

    /* Image uploader — second page */

    [data-testid="stFileUploaderDropzone"] {
        background: #14243A !important;
        border: 1px dashed #35D6D0 !important;
    }

    [data-testid="stFileUploaderDropzone"],
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzoneInstructions"],
    [data-testid="stFileUploaderDropzoneInstructions"] * {
        color: #FFFFFF !important;
    }

    [data-testid="stFileUploaderDropzone"] small {
        color: #D5E2F2 !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        background: #1D3855 !important;
        color: #FFFFFF !important;
        border: 1px solid #35D6D0 !important;
    }

    /* Uploaded file name and details */

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small {
        color: #EAF2FF !important;
    }

    /* Inputs and selectors */

    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        background: #14243A !important;
        color: #FFFFFF !important;
        border-color: #526B86 !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    .stTextInput input::placeholder,
    .stTextArea textarea::placeholder {
        color: #AFC1D6 !important;
        -webkit-text-fill-color: #AFC1D6 !important;
    }

    /* Selectbox and multiselect */

    [data-baseweb="select"] *,
    [data-baseweb="select"] input {
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }

    [data-baseweb="select"] > div {
        background: #14243A !important;
        border-color: #526B86 !important;
    }

    /* Dropdown menus */

    [data-baseweb="popover"],
    [data-baseweb="popover"] *,
    [data-baseweb="menu"],
    [data-baseweb="menu"] *,
    [role="listbox"],
    [role="listbox"] *,
    [role="option"] {
        background-color: #14243A !important;
        color: #FFFFFF !important;
    }

    [role="option"]:hover {
        background-color: #285070 !important;
    }

    /* Radio buttons, checkboxes, sliders */

    .stRadio label,
    .stRadio label *,
    .stCheckbox label,
    .stCheckbox label *,
    .stMultiSelect label,
    .stSelectbox label,
    .stSlider label {
        color: #EAF2FF !important;
    }

    [data-testid="stSlider"] *,
    [data-testid="stCheckbox"] *,
    [data-testid="stRadio"] * {
        color: #EAF2FF !important;
    }

    /* Metrics, tables and data */

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] {
        color: #FFFFFF !important;
    }

    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] *,
    [data-testid="stTable"],
    [data-testid="stTable"] * {
        color: #EAF2FF !important;
    }

    /* Alerts and status messages */

    [data-testid="stAlert"],
    [data-testid="stAlert"] * {
        color: #FFFFFF !important;
    }

    /* Tabs, if present */

    .stTabs [role="tab"] {
        color: #D5E2F2 !important;
    }

    .stTabs [role="tab"][aria-selected="true"] {
        color: #55DED8 !important;
    }

    /* Image alignment and readable image captions */
    [data-testid="stImage"] {
        width: 100% !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        text-align: center !important;
    }

    [data-testid="stImage"] img {
        display: block !important;
        max-width: 100% !important;
        height: auto !important;
        margin-left: auto !important;
        margin-right: auto !important;
    }

    [data-testid="stImage"] figcaption,
    [data-testid="stImage"] figcaption *,
    [data-testid="stImageCaption"],
    [data-testid="stImageCaption"] *,
    [data-testid="stImage"] p {
        color: #EAF2FF !important;
        -webkit-text-fill-color: #EAF2FF !important;
        text-align: center !important;
        font-weight: 500 !important;
    }

    /* Keep regular Streamlit captions bright as well */
    .stCaption,
    .stCaption *,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: #DCEBFA !important;
        -webkit-text-fill-color: #DCEBFA !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)



# ============================================================
# ANALYTICS HELPERS
# ============================================================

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
    if detections_a.empty or detections_b.empty:
        return [], []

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


def persist_inspection_models():
    """Keep selected detector names when the Inspection page is not rendered."""
    st.session_state.inspection_selected_models = list(
        st.session_state.inspection_selected_models_widget
    )


def persist_inspection_confidence():
    """Keep the confidence threshold when navigating between pages."""
    st.session_state.inspection_confidence = float(
        st.session_state.inspection_confidence_widget
    )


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


# ============================================================
# AUTOMATIC MODEL CHECKPOINT DOWNLOAD
# ============================================================

# The source code is distributed in the repository branch, while the large
# trained checkpoints are attached to this public GitHub Release.
MODEL_RELEASE_TAG = "v1.0-models"
MODEL_RELEASE_BASE_URL = (
    "https://github.com/mneochengrustno/Works/releases/download/"
    f"{MODEL_RELEASE_TAG}"
)

MODEL_ASSETS = [
    {
        "name": "YOLOv8",
        "filename": "yolov8_xray_best.pt",
        "path": YOLO_MODEL_PATH,
        "url": f"{MODEL_RELEASE_BASE_URL}/yolov8_xray_best.pt",
        "sha256": "3677308017d090ee76a7cfb62e997f43b23e1d81b9857fc491aa1a76f8941983",
    },
    {
        "name": "Faster R-CNN",
        "filename": "fasterrcnn_xray_baggage.pth",
        "path": FASTER_RCNN_MODEL_PATH,
        "url": f"{MODEL_RELEASE_BASE_URL}/fasterrcnn_xray_baggage.pth",
        "sha256": "3573de244cf41db3adeb7511aa7ca749b4ecc66dd62ce27a7da2df9f7382ed1e",
    },
]


def download_checkpoint(asset, progress_bar=None):
    """Download one public GitHub Release asset and verify its SHA-256 hash."""
    target_path = asset["path"]
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # Do not download a checkpoint that is already present locally.
    if target_path.exists() and target_path.stat().st_size > 0:
        return False

    temporary_path = target_path.with_name(target_path.name + ".download")
    if temporary_path.exists():
        temporary_path.unlink()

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

    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


_missing_assets = [
    asset
    for asset in MODEL_ASSETS
    if not asset["path"].exists() or asset["path"].stat().st_size == 0
]

MODEL_DOWNLOAD_ERRORS = []

if _missing_assets:
    with st.status(
        "Preparing trained model checkpoints from GitHub...",
        expanded=True,
    ) as download_status:
        for asset in _missing_assets:
            st.write(f"Downloading **{asset['filename']}** ...")
            progress = st.progress(0.0)

            try:
                download_checkpoint(asset, progress)
                progress.progress(1.0)
                st.write(f"Verified and saved: `{asset['filename']}`")
            except Exception as error:
                MODEL_DOWNLOAD_ERRORS.append(
                    f"{asset['filename']}: {error}"
                )
                st.error(
                    f"Could not download {asset['filename']}: {error}"
                )
            finally:
                progress.empty()

        if MODEL_DOWNLOAD_ERRORS:
            download_status.update(
                label="Some model checkpoints are unavailable",
                state="error",
                expanded=True,
            )
        else:
            download_status.update(
                label="Both trained model checkpoints are ready",
                state="complete",
                expanded=False,
            )

# Calculate availability only after the automatic download attempt.
AVAILABLE_MODELS = [
    name
    for name, config in MODELS.items()
    if config["path"].exists() and config["path"].stat().st_size > 0
]


# ============================================================
# SESSION STATE
# ============================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None

if "uploaded_image_hash" not in st.session_state:
    st.session_state.uploaded_image_hash = None

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None

# Keep the original upload across page navigation. Streamlit may reset the
# file_uploader widget when its page is not rendered, so its bytes are stored
# independently in session_state.
if "uploaded_image_bytes" not in st.session_state:
    st.session_state.uploaded_image_bytes = None

if "uploaded_image_name" not in st.session_state:
    st.session_state.uploaded_image_name = None

if "inspection_selected_models" not in st.session_state:
    st.session_state.inspection_selected_models = list(AVAILABLE_MODELS)

if "inspection_confidence" not in st.session_state:
    st.session_state.inspection_confidence = 0.25


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.markdown(
    """
    <div style="
        padding: 0.4rem 0 1.5rem 0;
    ">
        <div style="
            font-size: 0.7rem;
            color: #35d6d0;
            font-weight: 800;
            letter-spacing: 2.5px;
            margin-bottom: 0.6rem;
        ">
            COMPUTER VISION SYSTEM
        </div>
        <div style="
            font-size: 1.55rem;
            font-weight: 800;
            color: #edf7ff;
            letter-spacing: -0.8px;
        ">
            X-RAY<span style="color:#35d6d0;">.</span>
        </div>
        <div style="
            font-size: 0.8rem;
            color: #91a6bb;
            margin-top: 0.2rem;
        ">
            Inspection Platform
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "WORKSPACE",
    [
        "Dashboard",
        "Image Inspection",
        "Model Comparison",
        "Model Information"
    ],
    key="workspace_page"
)

# Streamlit preserves the previous page's scroll offset during reruns.
# Reset the main document and its possible scroll containers only when the
# selected workspace page actually changes. This keeps navigation immediate
# without disturbing the current scroll position during ordinary widget use.
previous_page = st.session_state.get("_previous_workspace_page")
if previous_page != page:
    st.session_state._previous_workspace_page = page
    components.html(
        """
        <script>
        const resetMainScroll = () => {
            try {
                const parentWindow = window.parent;
                const parentDocument = parentWindow.document;
                const selectors = [
                    'section.main',
                    'section[data-testid="stMain"]',
                    '[data-testid="stAppViewContainer"]',
                    '[data-testid="stMainBlockContainer"]'
                ];

                selectors.forEach((selector) => {
                    const element = parentDocument.querySelector(selector);
                    if (element) element.scrollTop = 0;
                });

                if (parentDocument.scrollingElement) {
                    parentDocument.scrollingElement.scrollTop = 0;
                }
                parentDocument.documentElement.scrollTop = 0;
                parentDocument.body.scrollTop = 0;
                parentWindow.scrollTo(0, 0);
            } catch (error) {
                // Navigation remains functional if browser security blocks access.
            }
        };

        requestAnimationFrame(() => {
            requestAnimationFrame(resetMainScroll);
        });
        </script>
        """,
        height=0,
        width=0,
        scrolling=False
    )

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div style="
        color: #60758b;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 1.8px;
        margin-bottom: 0.8rem;
    ">
        MODEL STATUS
    </div>
    """,
    unsafe_allow_html=True
)

for model_name, config in MODELS.items():

    if config["path"].exists():
        st.sidebar.success(f"{model_name} · Ready")
    else:
        st.sidebar.error(f"{model_name} · Missing")

st.sidebar.divider()

st.sidebar.markdown(
    """
    <div style="
        color: #60758b;
        font-size: 0.7rem;
        line-height: 1.7;
    ">
        LOCAL DEPLOYMENT<br>
        <span style="color:#35d6d0;">●</span> CPU inference enabled
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="eyebrow">SYSTEM OVERVIEW / 01</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">'
        'X-Ray <span>Inspection</span>'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Intelligent computer vision for automated baggage security screening.'
        '</div>',
        unsafe_allow_html=True
    )

    # Kept only the two useful metrics; removed the third architecture card.
    col1, col2 = st.columns(2)

    col1.metric("Available Models", len(MODELS))
    col2.metric("Connected Models", len(AVAILABLE_MODELS))

    st.divider()

    st.markdown(
        '<div class="eyebrow">01 / DETECTION ENGINES</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### YOLOv8")

        st.write(
            "A trained single-stage object detection model "
            "designed to identify objects in X-ray baggage images."
        )

        st.write("**Architecture:** YOLOv8")
        st.write("**Task:** Object Detection")
        st.write("**Inference device:** CPU")
        st.write("**Checkpoint:** `yolov8_xray_best.pt`")

        if YOLO_MODEL_PATH.exists():
            st.success("Checkpoint available")
        else:
            st.error("Checkpoint missing")

    with right:

        st.markdown("### Faster R-CNN")

        st.write(
            "A two-stage object detection model using "
            "ResNet-50 and Feature Pyramid Network."
        )

        st.write("**Architecture:** Faster R-CNN")
        st.write("**Backbone:** ResNet-50")
        st.write("**Feature extraction:** FPN")
        st.write("**Inference device:** CPU")
        st.write("**Checkpoint:** `fasterrcnn_xray_baggage.pth`")

        if FASTER_RCNN_MODEL_PATH.exists():
            st.success("Checkpoint available")
        else:
            st.error("Checkpoint missing")

    st.divider()

    st.markdown(
        '<div class="eyebrow">02 / SYSTEM READINESS</div>',
        unsafe_allow_html=True
    )

    st.write("YOLOv8 inference engine")
    st.progress(1.0 if YOLO_MODEL_PATH.exists() else 0.0)

    st.write("Faster R-CNN inference engine")
    st.progress(
        1.0 if FASTER_RCNN_MODEL_PATH.exists() else 0.0
    )


# ============================================================
# IMAGE INSPECTION
# ============================================================

elif page == "Image Inspection":

    st.markdown(
        '<div class="eyebrow">WORKSPACE / 02</div>',
        unsafe_allow_html=True
    )

    st.title("Image Inspection")

    st.write(
        "Upload an X-ray baggage image and select "
        "one or more trained detection models."
    )

    uploaded_file = st.file_uploader(
        "Choose an X-ray image",
        type=["png", "jpg", "jpeg", "bmp"],
        key="xray_uploader"
    )

    if not AVAILABLE_MODELS:
        st.error(
            "No model checkpoints are available. "
            "Check the models directory."
        )
        st.stop()

    # A newly uploaded file replaces the saved image and invalidates only
    # the previous analysis. Navigating to another page does not erase it.
    if uploaded_file is not None:
        new_image_bytes = uploaded_file.getvalue()
        new_image_hash = hashlib.sha256(new_image_bytes).hexdigest()

        if new_image_hash != st.session_state.uploaded_image_hash:
            st.session_state.analysis_results = None
            st.session_state.uploaded_image_hash = new_image_hash

        # Always refresh the stored bytes/name, including after a hot reload
        # where the hash may already exist but the new persistent fields do not.
        st.session_state.uploaded_image_bytes = new_image_bytes
        st.session_state.uploaded_image_name = uploaded_file.name

    saved_image_bytes = st.session_state.uploaded_image_bytes

    if saved_image_bytes is not None:
        try:
            image = Image.open(BytesIO(saved_image_bytes)).convert("RGB")
            st.session_state.uploaded_image = image
        except Exception as error:
            st.error(f"Could not open the uploaded image: {error}")
            st.stop()

        st.divider()

        st.markdown(
            '<div class="eyebrow">01 / INPUT IMAGE</div>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            width=600
        )

        st.caption(
            f"Filename: {st.session_state.uploaded_image_name or 'Uploaded image'} | "
            f"Resolution: {image.width} × {image.height}"
        )

        st.divider()

        st.markdown(
            '<div class="eyebrow">02 / CONFIGURATION</div>',
            unsafe_allow_html=True
        )

        # Rehydrate widget values after navigation; Streamlit may discard
        # widget keys while another page is displayed, so saved values live
        # under separate session-state keys.
        if "inspection_selected_models_widget" not in st.session_state:
            st.session_state.inspection_selected_models_widget = [
                name for name in st.session_state.inspection_selected_models
                if name in AVAILABLE_MODELS
            ]

        if "inspection_confidence_widget" not in st.session_state:
            st.session_state.inspection_confidence_widget = float(
                st.session_state.inspection_confidence
            )

        selected_models = st.multiselect(
            "Select Detection Models",
            options=AVAILABLE_MODELS,
            key="inspection_selected_models_widget",
            on_change=persist_inspection_models
        )

        confidence = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            key="inspection_confidence_widget",
            on_change=persist_inspection_confidence,
            help="Minimum confidence required for a detection."
        )

        if st.button(
            "▶  Run Analysis",
            type="primary",
            use_container_width=True
        ):

            if not selected_models:

                st.warning(
                    "Select at least one detection model."
                )

            else:

                new_results = {}

                try:

                    progress = st.progress(0.0)

                    for index, model_name in enumerate(
                        selected_models
                    ):

                        config = MODELS[model_name]

                        with st.spinner(
                            f"Running {model_name}..."
                        ):

                            result = config["function"](
                                model_name,
                                image,
                                confidence
                            )

                        new_results[model_name] = result

                        progress.progress(
                            (index + 1) / len(selected_models)
                        )

                    st.session_state.analysis_results = new_results

                    st.success(
                        "Analysis completed successfully."
                    )

                except Exception as error:

                    st.session_state.analysis_results = None

                    st.error(
                        f"Model inference failed: {error}"
                    )

        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        results = st.session_state.analysis_results

        if results:

            st.divider()

            st.markdown(
                '<div class="eyebrow">03 / ANALYSIS OUTPUT</div>',
                unsafe_allow_html=True
            )

            st.header("Detection Results")

            for model_name, result in results.items():

                st.subheader(model_name)

                metric_col1, metric_col2 = st.columns(2)

                metric_col1.metric(
                    "Detected Objects",
                    result["count"]
                )

                metric_col2.metric(
                    "Inference Time",
                    f"{result['inference_time']:.3f} s"
                )

                st.markdown("#### Detection Visualization")

                st.image(
                    result["image"],
                    width=600,
                    caption=f"{model_name} detection output"
                )

                st.markdown("#### Detected Objects")

                if result["count"] > 0:

                    display_df = result["detections"].copy()

                    display_df["Confidence"] = (
                        display_df["Confidence"].map(
                            lambda value: f"{value:.2%}"
                        )
                    )

                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No objects detected above the "
                        "selected confidence threshold."
                    )

                st.divider()

    else:
        st.info("Upload an image to start the inspection.")


# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    st.markdown(
        '<div class="eyebrow">ANALYTICS / 03</div>',
        unsafe_allow_html=True
    )

    st.title("Model Performance Analysis")
    st.write(
        "A multi-dimensional analysis of detection output, confidence, "
        "inference latency, bounding-box geometry and spatial distribution."
    )

    results = st.session_state.analysis_results
    source_image = st.session_state.uploaded_image

    if not results:
        st.info(
            "Run an image analysis first. For a direct comparison, "
            "select both YOLOv8 and Faster R-CNN on the same image."
        )
    elif source_image is None:
        st.warning("The source image is not available in the current session. Please run the analysis again.")
    else:
        image_width, image_height = source_image.size
        model_colors = {
            YOLO_MODEL_NAME: "#35D6D0",
            FASTER_RCNN_MODEL_NAME: "#579BFF"
        }
        fallback_colors = ["#35D6D0", "#579BFF", "#A78BFA"]

        prepared = {}
        summaries = []
        for model_index, (model_name, result) in enumerate(results.items()):
            frame = prepare_detection_frame(result, image_width, image_height)
            prepared[model_name] = frame
            summaries.append(
                summarize_detections(
                    model_name,
                    result,
                    frame,
                    image_width,
                    image_height
                )
            )

        summary_df = pd.DataFrame(summaries)
        color_map = {
            model_name: model_colors.get(model_name, fallback_colors[index % len(fallback_colors)])
            for index, model_name in enumerate(results.keys())
        }
        all_detections = []
        for model_name, frame in prepared.items():
            if not frame.empty:
                model_frame = frame.copy()
                model_frame["Model"] = model_name
                all_detections.append(model_frame)
        combined_df = pd.concat(all_detections, ignore_index=True) if all_detections else pd.DataFrame()

        # Header context and quick indicators
        st.markdown(
            f'<div class="subtitle">Test image: {image_width} × {image_height} px · '
            f'{len(results)} model(s) evaluated · Same input image</div>',
            unsafe_allow_html=True
        )

        total_detections = int(summary_df["Detections"].sum())
        fastest_row = summary_df.loc[summary_df["Inference Time (s)"].idxmin()]
        confidence_values = summary_df["Mean Confidence"].replace([np.inf, -np.inf], np.nan).dropna()
        confidence_gap = (
            abs(float(confidence_values.iloc[0]) - float(confidence_values.iloc[1])) * 100.0
            if len(confidence_values) == 2 else None
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total detections", total_detections)
        k2.metric("Fastest inference", f"{float(fastest_row['Inference Time (s)']):.3f} s")
        k3.metric(
            "Highest mean confidence",
            f"{float(summary_df['Mean Confidence'].max()):.1%}" if len(summary_df) else "—",
            help="Confidence is the detector's score, not a measure of correctness."
        )
        k4.metric("Mean-confidence gap", f"{confidence_gap:.1f} pp" if confidence_gap is not None else "—")
        st.caption(f"Fastest model on this image: **{fastest_row['Model']}**")

        st.divider()
        st.markdown('<div class="eyebrow">01 / MULTI-METRIC SCORECARD</div>', unsafe_allow_html=True)
        st.subheader("Quantitative comparison")

        display_columns = [
            "Model",
            "Detections",
            "Inference Time (s)",
            "Detections per Second (image-level)",
            "Detections per Megapixel",
            "Mean Confidence",
            "Median Confidence",
            "Confidence Std. Dev.",
            "Mean Box Area (% image)",
            "Median Box Area (% image)",
            "Mean Box Aspect Ratio",
            "Mean Center Offset (% diagonal)",
            "Grid Occupancy (%)",
            "Near-edge Detections (%)",
            "Class Entropy (bits)",
            "Aggregate Box Area (% image)"
        ]
        scorecard = summary_df[display_columns].copy()
        numeric_score_columns = scorecard.select_dtypes(include=[np.number]).columns
        scorecard[numeric_score_columns] = scorecard[numeric_score_columns].round(4)
        st.dataframe(scorecard, use_container_width=True, hide_index=True)

        st.caption(
            "All statistics describe the models' predictions on this single image. "
            "They are descriptive diagnostics, not accuracy metrics."
        )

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
                st.info("Neither model returned detections for this image; confidence distributions are unavailable.")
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
            if len(prepared) != 2:
                st.info("Select and run both models on the same image to calculate box-level agreement.")
            else:
                model_names = list(prepared.keys())
                frame_a = prepared[model_names[0]]
                frame_b = prepared[model_names[1]]
                matches, unmatched = match_model_boxes(frame_a, frame_b, iou_threshold=0.50)

                matched_count = len(matches)
                max_count = max(len(frame_a), len(frame_b))
                agreement_rate = matched_count / max_count * 100.0 if max_count else 0.0
                mean_matched_iou = float(np.mean([item["IoU"] for item in matches])) if matches else 0.0

                a1, a2, a3, a4 = st.columns(4)
                a1.metric("Matched box pairs", matched_count)
                a2.metric("Agreement coverage", f"{agreement_rate:.1f}%")
                a3.metric("Mean IoU of matches", f"{mean_matched_iou:.3f}")
                a4.metric("IoU threshold", "0.50")

                st.write(
                    "Boxes are matched one-to-one using descending Intersection over Union (IoU). "
                    "Agreement coverage = matched pairs / max(number of detections from either model). "
                    "Class labels are deliberately ignored because the semantic class mapping has not been verified."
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
                        st.info("No detection pairs reached IoU ≥ 0.50.")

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

                - **Mean confidence:** \(\bar c = \frac{1}{N}\sum_{i=1}^{N} c_i\).
                - **Confidence standard deviation:** \(\sigma_c = \sqrt{\frac{1}{N}\sum_i(c_i-\bar c)^2}\).
                - **Relative box area:** \(A_i^{rel}=\frac{(x_{2i}-x_{1i})(y_{2i}-y_{1i})}{WH}\times100\%\).
                - **Aspect ratio:** \(r_i=\frac{x_{2i}-x_{1i}}{y_{2i}-y_{1i}}\).
                - **Center offset:** distance between a box center and image center, divided by the image diagonal.
                - **Grid occupancy:** number of occupied cells in a 4×4 image grid divided by 16.
                - **Class entropy:** \(H=-\sum_k p_k\log_2 p_k\), describing the diversity of predicted class IDs.
                - **Intersection over Union:** \(IoU(A,B)=\frac{|A\cap B|}{|A\cup B|}\).

                **Important limitation:** these indicators characterize the detections generated on one image. They do not measure correctness.
                Precision, Recall, F1-score and mAP require ground-truth bounding-box annotations and cannot be calculated from predictions alone.
                Class entropy is calculated from predicted numeric class IDs; it should not be interpreted as a semantic cross-model comparison unless the class-ID mappings are identical.
                """
            )


# ============================================================
# MODEL INFORMATION
# ============================================================

elif page == "Model Information":

    st.markdown(
        '<div class="eyebrow">CONFIGURATION / 04</div>',
        unsafe_allow_html=True
    )

    st.title("Model Information")

    # --------------------------------------------------------
    # YOLOv8
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="eyebrow">01 / SINGLE-STAGE DETECTOR</div>',
        unsafe_allow_html=True
    )

    st.subheader("YOLOv8")

    st.write(
        "A trained single-stage object detection model "
        "for X-ray baggage image analysis."
    )

    yolo_col1, yolo_col2 = st.columns(2)

    with yolo_col1:

        st.write("**Architecture:** YOLOv8")
        st.write("**Task:** Object Detection")
        st.write("**Inference device:** CPU")
        st.write("**Input format:** RGB")

    with yolo_col2:

        st.write("**Checkpoint:** `yolov8_xray_best.pt`")
        st.write("**Number of classes:** 5")
        st.write("**Model source:** Trained checkpoint")

    if YOLO_MODEL_PATH.exists():

        model_size = YOLO_MODEL_PATH.stat().st_size / (1024 ** 2)

        st.write(f"File size: {model_size:.2f} MB")
        st.success("YOLOv8 checkpoint available")

    else:

        st.error("YOLOv8 checkpoint missing")

    # --------------------------------------------------------
    # FASTER R-CNN
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="eyebrow">02 / TWO-STAGE DETECTOR</div>',
        unsafe_allow_html=True
    )

    st.subheader("Faster R-CNN")

    st.write(
        "A two-stage object detection model using "
        "ResNet-50 as backbone and Feature Pyramid Network."
    )

    faster_col1, faster_col2 = st.columns(2)

    with faster_col1:

        st.write("**Architecture:** Faster R-CNN")
        st.write("**Backbone:** ResNet-50")
        st.write("**Feature extraction:** FPN")
        st.write("**Task:** Object Detection")

    with faster_col2:

        st.write("**Inference device:** CPU")
        st.write("**Checkpoint:** `fasterrcnn_xray_baggage.pth`")
        st.write("**Foreground classes:** 5")
        st.write("**Model source:** Trained checkpoint")

    if FASTER_RCNN_MODEL_PATH.exists():

        model_size = (
            FASTER_RCNN_MODEL_PATH.stat().st_size / (1024 ** 2)
        )

        st.write(f"File size: {model_size:.2f} MB")
        st.success("Faster R-CNN checkpoint available")

    else:

        st.error("Faster R-CNN checkpoint missing")

    # --------------------------------------------------------
    # CLASS INFORMATION
    # --------------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="eyebrow">03 / CLASS CONFIGURATION</div>',
        unsafe_allow_html=True
    )

    st.subheader("Class Information")

    st.write(
        "The semantic names of the object classes "
        "have not yet been configured."
    )

    class_col1, class_col2 = st.columns(2)

    with class_col1:

        st.markdown("**YOLOv8 class identifiers**")

        yolo_classes = pd.DataFrame({
            "Class ID": [0, 1, 2, 3, 4],
            "Class Name": ["0", "1", "2", "3", "4"]
        })

        st.dataframe(
            yolo_classes,
            use_container_width=True,
            hide_index=True
        )

    with class_col2:

        st.markdown("**Faster R-CNN class identifiers**")

        faster_classes = pd.DataFrame({
            "Class ID": [1, 2, 3, 4, 5],
            "Class Name": [
                "Class 1",
                "Class 2",
                "Class 3",
                "Class 4",
                "Class 5"
            ]
        })

        st.dataframe(
            faster_classes,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Class ID 0 is reserved for background "
            "in Faster R-CNN."
        )
