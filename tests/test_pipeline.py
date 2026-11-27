"""Transcription-pipeline tests that need neither torch nor the Chandra model."""
import json

import pymupdf
from PIL import Image, ImageDraw

import transcribe
from common import ROOT


def ruled_page(width=600, height=800):
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    for y in range(60, height - 40, 32):
        draw.line((30, y, width - 30, y), fill=(150, 150, 200), width=1)
        for x in range(50, width - 80, 44):
            draw.text((x, y - 16), "word", fill="black")
    return image


class FakeChandra:
    """Writes Chandra-style dumps per page folder: a string becomes one block, a list is used as chunks."""

    def __init__(self, pages, fail=()):
        self.pages, self.fail, self.calls = pages, set(fail), []

    def parse(self, image, directory, require_regions=False):
        self.calls.append((directory.name, image.size))
        if directory.name in self.fail:
            raise RuntimeError("Chandra reached the token limit (usually a repetition loop).")
        directory.mkdir(parents=True, exist_ok=True)
        chunks = self.pages.get(directory.name, "")
        if isinstance(chunks, str):
            chunks = [{"label": "Text", "content": f"<p>{chunks}</p>", "bbox": [10, 10, 300, 100]}] if chunks else []
        (directory / "chunks.json").write_text(json.dumps(chunks))
        (directory / "metadata.json").write_text(json.dumps({"page_box": [0, 0, *image.size]}))
        return [], ""


def block(text, bbox, label="Text"):
    return {"label": label, "content": f"<p>{text}</p>", "bbox": bbox}


def test_sideways_and_upside_down_pages_are_turned_by_reading_order(tmp_path):
    upright = ruled_page()
    assert transcribe.line_contrast(upright) > 1.2
    sideways = upright.rotate(90, expand=True)  # counter-clockwise: the page top is now on the left
    assert transcribe.line_contrast(sideways) < transcribe.SIDEWAYS_RATIO

    # Blocks read left to right on the 800x600 sideways scan, footer ignored => turn 90° clockwise.
    chandra = FakeChandra({"page_0001": [
        block("first answer", [100, 50, 200, 550]), block("Page 3", [780, 10, 795, 80], "Page-Footer"),
        block("second answer", [400, 50, 500, 550])]})
    reading = transcribe.read_page(chandra, sideways, tmp_path / "page_0001")
    assert reading["rotation"] == 90 and reading["image"].size == upright.size
    assert reading["page_box"] == [0, 0, 600, 800]
    assert reading["chunks"][0]["bbox"] == [50, 100, 550, 200]  # first answer is now at the top
    assert "sideways" in reading["warnings"][0]

    chandra = FakeChandra({"page_0002": [block("first", [500, 50, 600, 550]), block("second", [100, 50, 200, 550])]})
    assert transcribe.read_page(chandra, sideways, tmp_path / "page_0002")["rotation"] == 270

    chandra = FakeChandra({"page_0003": [block("first", [50, 600, 550, 700]), block("second", [50, 100, 550, 200])]})
    flipped = transcribe.read_page(chandra, upright, tmp_path / "page_0003")
    assert flipped["rotation"] == 180 and flipped["chunks"][0]["bbox"] == [50, 100, 550, 200]

    # Normal page: no turn, and the cached dump is reused instead of calling the model again.
    chandra = FakeChandra({"page_0004": [block("first", [50, 100, 550, 200]), block("second", [50, 600, 550, 700])]})
    assert transcribe.read_page(chandra, upright, tmp_path / "page_0004")["rotation"] == 0
    assert transcribe.read_page(chandra, upright, tmp_path / "page_0004")["warnings"] == []
    assert len(chandra.calls) == 1


def test_failed_page_is_retried_smaller_then_isolated(tmp_path, monkeypatch):
    source = tmp_path / "script.pdf"
    document = pymupdf.open()
    for _ in range(2):
        page = document.new_page(width=300, height=400)
        page.insert_text((40, 60), "JUNK SCANNER LAYER")
    document.save(source)
    monkeypatch.setattr(transcribe, "render_pdf", lambda path, dpi: iter([(1, ruled_page()), (2, ruled_page())]))

    chandra = FakeChandra({"page_0001": "first answer about the water cycle"}, fail={"page_0002"})
    manifest = transcribe.transcribe(source, tmp_path / "out", ROOT / "config.yaml", chandra)

    assert [name for name, _ in chandra.calls].count("page_0002") == 2  # full size, then 75 %
    assert chandra.calls[-1][1] == (450, 600)
    first, second = manifest["pages"]
    assert first["error"] is None and first["chunks"][0]["text"] == "first answer about the water cycle"
    assert second["error"] and second["chunks"] == [] and "transcription failed" in second["warnings"][0]
    with pymupdf.open(tmp_path / "out" / manifest["files"]["searchable_pdf"]) as searchable:
        text = searchable[0].get_text()
    assert "JUNK" not in text and "first answer" in text


def test_rotated_scan_gets_upright_text_layer():
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    transcribe.prepare_scan_page(page, 90)
    transcribe._fit_invisible_text(page, pymupdf.Rect(20, 20, 300, 60), "hello upright world")
    assert page.rotation == 90 and page.rect.width == 800
    words = page.get_text("words")
    first = pymupdf.Rect(words[0][:4]) * page.rotation_matrix
    assert words[0][4] == "hello" and first.x0 < 40 and first.y0 < 40


def test_answer_text_cleanup():
    chunks = [
        {"label": "text", "content": "<p>① In the 19<sup>th</sup> century Phule<sup>^</sup> and "
                                     "<del>Samaj</del> Samaj</p>", "bbox": [0, 0, 500, 100]},
        {"label": "text", "content": "<p>Scanned with OKEN Scanner</p>", "bbox": [0, 900, 500, 950]},
    ]
    out = transcribe.page_chunks(chunks, [0, 0, 1000, 1000], (1000, 1000))
    assert len(out) == 1
    assert out[0]["plain_text"] == "1 In the 19th century Phule and Samaj"
    assert "~~Samaj~~" in out[0]["text"]
