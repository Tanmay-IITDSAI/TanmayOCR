from __future__ import annotations

from pathlib import Path

import fitz
import numpy as np
import pdfplumber
from PIL import Image

from common import Settings
from ellmw_preprocess import binarize, runs


def inspect_page(path: Path, number: int, image: Image.Image, cfg: Settings) -> dict:
    with fitz.open(path) as document:
        page = document[number - 1]
        native_chars = len(page.get_text().strip())
        placements = page.get_image_info()
        area = page.rect.width * page.rect.height
        coverage = [
            min(1.0, abs(fitz.Rect(item["bbox"]) & page.rect) / area)
            for item in placements
        ]
    with pdfplumber.open(path) as document:
        table_count = len(document.pages[number - 1].find_tables())
    ink = binarize(image, cfg.preprocess) == 0
    lines = runs(ink.sum(axis=1) >= cfg.preprocess["min_ink_pixels"],
                 cfg.preprocess["line_gap"])
    widths = []
    for top, bottom in lines:
        xs = np.flatnonzero(ink[top:bottom].any(axis=0))
        widths.append(float((xs[-1] - xs[0] + 1) / image.width) if xs.size else 0)
    rules = cfg.router
    raster_scan = bool(coverage) and max(coverage) >= rules["full_page_image_coverage"]
    figure_count = sum(
        item < rules["full_page_image_coverage"] for item in coverage
    )
    # A full-page raster is a scan, not evidence that the page contains a diagram.
    simple = (
        len(lines) >= rules["min_text_lines"]
        and max((bottom - top) / image.height for top, bottom in lines)
        < rules["max_line_height_fraction"]
        and float(ink.mean()) < rules["max_ink_fraction"]
        and float(np.mean(np.asarray(widths) >= rules["min_line_width_fraction"]))
        >= rules["min_single_column_fraction"]
        and not raster_scan
    )
    # Raster scans hide figure/table structure from native inspection; remain conservative.
    if native_chars >= rules["native_text_chars"]:
        route, reason = "A", "Native text requires printed/handwritten separation."
    elif native_chars > 0:
        route, reason = "D", "Sparse native text: uncertain mixed layout."
    elif table_count or figure_count:
        route, reason = "B", "Embedded figures or native table structure."
    elif simple:
        route, reason = "C", "Single-column projection, no hidden raster structure."
    else:
        route, reason = "D", "Scanned or uncertain layout: use Chandra conservatively."
    return {
        "page": number, "route": route, "reason": reason,
        "native_text_chars": native_chars, "embedded_images": len(placements),
        "full_page_scan": raster_scan, "figure_candidates": figure_count,
        "native_tables": table_count, "projection_lines": len(lines),
        "simple_layout_heuristic": simple, "image_size": list(image.size),
    }
