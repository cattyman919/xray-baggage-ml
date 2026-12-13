"""Discover and decode baggage scans from the workspace or an upload."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps

SCAN_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
DATASET_GROUPS = {
    "ThreatsRGB": "Threats · RGB",
    "NotThreats": "Non-threat scans",
    "HighLow": "High- and low-energy scans",
}


def list_dataset_scans(root: Path) -> dict[str, tuple[str, ...]]:
    groups = {}
    for group in DATASET_GROUPS:
        directory = root / group
        if directory.is_symlink() or not directory.is_dir():
            continue
        names = tuple(sorted(
            file.name for file in directory.iterdir()
            if not file.is_symlink() and file.is_file() and file.suffix.lower() in SCAN_SUFFIXES
        ))
        if names:
            groups[group] = names
    return groups


def open_dataset_scan(root: Path, group: str, filename: str) -> Image.Image:
    if group not in DATASET_GROUPS or Path(filename).name != filename:
        raise ValueError("Invalid local scan selection")
    candidate = root / group / filename
    path = candidate.resolve(strict=True)
    if (
        candidate.parent.is_symlink() or candidate.is_symlink()
        or not path.is_relative_to(root.resolve())
        or path.suffix.lower() not in SCAN_SUFFIXES
    ):
        raise ValueError("Scan is outside the supported dataset files")
    return decode_scan(path)


def decode_scan(source: Path | BinaryIO) -> Image.Image:
    """Return detached RGB pixels for both display and inference."""
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original)
        if image.mode.startswith("I;16") or (image.mode == "I" and original.format == "TIFF"):
            pixels = np.asarray(image, dtype=np.float32)
            low, high = np.percentile(pixels, (1, 99))
            if high > low:
                scaled = (pixels - low) * (255.0 / (high - low))
            else:
                scaled = pixels / 257.0
            image = Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8))
        elif "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return image.convert("RGB")


def dataset_thumbnail(root: Path, group: str, filename: str) -> bytes:
    """Encode a small preview without keeping the full-resolution image."""
    image = open_dataset_scan(root, group, filename)
    image.thumbnail((280, 180), Image.Resampling.LANCZOS)
    with BytesIO() as output:
        image.save(output, format="JPEG", quality=85)
        return output.getvalue()
