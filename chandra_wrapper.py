from __future__ import annotations

import gc
import os
from pathlib import Path

from bs4 import BeautifulSoup
from PIL import Image

from common import BBox, Region, Settings, write_json


def pixel_bbox(box: list, source_size: tuple[int, int], target_size: tuple[int, int]) -> BBox:
    if len(box) != 4 or min(source_size) <= 0:
        raise ValueError(f"Invalid bounding box or coordinate frame: {box}, {source_size}")
    width, height = target_size
    scaled = [
        round(float(value) * target_size[index % 2] / source_size[index % 2])
        for index, value in enumerate(box)
    ]
    x0, y0, x1, y1 = scaled
    result = (max(0, min(width, x0)), max(0, min(height, y0)),
              max(0, min(width, x1)), max(0, min(height, y1)))
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"Empty/inverted bounding box: {box}")
    return result


def regions_from_chunks(
    chunks: list[dict], source_size: tuple[int, int],
    target_size: tuple[int, int], config: dict,
) -> list[Region]:
    regions = []
    for chunk in chunks:
        label = str(chunk["label"]).strip().lower().replace("_", "-")
        soup = BeautifulSoup(chunk.get("content", ""), "html.parser")
        if label in config["excluded_labels"]:
            continue
        # Chandra's generic Text label does not prove that a region is handwritten.
        if label not in config["text_labels"]:
            continue
        for deleted in soup.find_all(["del", "s", "strike"]):
            deleted.decompose()
        text = soup.get_text(" ", strip=True)
        if not text:
            continue
        regions.append(Region(
            bbox=pixel_bbox(chunk["bbox"], source_size, target_size),
            label=label, text=text, handwriting_verified=label == "handwriting",
        ))
    return regions


class Chandra:
    """Chandra OCR. Backend: EHAR_CHANDRA_METHOD=hf (local GPU, default) or vllm (OpenAI-compatible
    server set by VLLM_API_BASE / VLLM_API_KEY / VLLM_MODEL_NAME, so the web app can run on a CPU host)."""

    def __init__(self, cfg: Settings):
        self.cfg = cfg
        self.manager = None
        self.method = os.environ.get("EHAR_CHANDRA_METHOD", cfg.chandra.get("method", "hf")).lower()
        if self.method not in ("hf", "vllm"):
            raise ValueError("EHAR_CHANDRA_METHOD must be 'hf' or 'vllm'.")

    def parse(self, image: Image.Image, directory: Path,
              require_regions: bool = True) -> tuple[list[Region], str]:
        from chandra import BatchInputItem, InferenceManager
        from chandra.settings import settings

        if self.manager is None:
            if self.method == "hf":
                settings.MODEL_CHECKPOINT = self.cfg.chandra["model"]
                settings.TORCH_DEVICE = os.environ.get("EHAR_DEVICE", self.cfg.ellmw["device"])
            self.manager = InferenceManager(method=self.method)
        result, = self.manager.generate(
            [BatchInputItem(image=image, prompt_type="ocr_layout")],
            max_output_tokens=self.cfg.chandra["max_output_tokens"],
        )
        if result.error:
            raise RuntimeError("Chandra reported a generation error.")
        if result.token_count >= self.cfg.chandra["max_output_tokens"]:
            raise RuntimeError("Chandra reached the token limit (usually a repetition loop).")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "transcription.md").write_text(result.markdown, encoding="utf-8")
        (directory / "raw.html").write_text(result.raw, encoding="utf-8")
        write_json(directory / "chunks.json", result.chunks)
        write_json(directory / "metadata.json", {
            "model": self.cfg.chandra["model"], "page_box": result.page_box,
            "token_count": result.token_count, "coordinate_units": "rendered_image_pixels",
            "handwriting_only_labels_available": any(
                str(chunk["label"]).lower() == "handwriting" for chunk in result.chunks
            ),
        })
        source_size = (result.page_box[2], result.page_box[3])
        regions = regions_from_chunks(result.chunks, source_size, image.size, self.cfg.chandra)
        if require_regions and result.markdown.strip() and not regions:
            raise RuntimeError("Chandra produced text but no supported text regions; inspect chunks.json.")
        return regions, result.markdown

    def close(self) -> None:
        self.manager = None
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
