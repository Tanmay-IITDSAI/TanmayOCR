"""Chandra-only transcription of scanned answer scripts (single PDF, folder, or ZIP of PDFs).

Per PDF, inside documents/<name>/:
  <name>_typed.pdf          typed transcription, one page per scanned page
  <name>_side_by_side.pdf   each scanned page next to its transcription (for checking)
  <name>_searchable.pdf     the original scans with an invisible, selectable/searchable text layer
  <name>.txt / <name>.md    plain transcript (struck-out text as ~~text~~)
  pages/page_NNNN.jpg|html  page image and sanitised Chandra HTML
  manifest.json             provenance and per-page chunks

Per batch: index.html (offline static website), summary.csv, batch_manifest.json and a ZIP of all of it.

Usage:
  .venv/bin/python transcribe.py "sample_script.pdf" --output outputs/transcripts/sample
  .venv/bin/python transcribe.py scripts.zip --output outputs/transcripts/batch1   # -> batch1.zip
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import shutil
import time
import unicodedata
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pymupdf
from bs4 import BeautifulSoup
from PIL import Image, ImageFilter

from chandra_wrapper import Chandra
from common import ROOT, file_hash, load_config, write_json
from renderer import render_pdf

AUTHOR = "Tanmay Kumar Shrivastava"
TOOL = "E-HAR answer-script transcription (Chandra OCR)"
REVIEW_NOTE = "Machine transcription — review against the scan before grading."
ALLOWED_TAGS = {
    "p", "br", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6", "b", "strong", "i", "em",
    "u", "del", "s", "strike", "sup", "sub", "table", "thead", "tbody", "tr", "td", "th", "span",
}
DROPPED_LABELS = {"image", "figure", "picture"}
# Phone-scanner app stamps ("Scanned with OKEN Scanner", "Scanned by CamScanner") are not student writing.
SCANNER_WATERMARK = re.compile(r"\s*scanned (with|by) [\w .-]{0,30}scanner\s*", re.IGNORECASE)
MAX_ZIP_FILES = 200
MAX_UNZIPPED_BYTES = 2 * 1024**3
WEB_IMAGE_WIDTH = 1700
SIDEWAYS_RATIO = 0.8      # row/column ink-profile contrast below this => text runs vertically
LOW_ENGLISH_RATIO = 0.45  # Latin-script pages scoring below this get a "check closely" warning
RETRY_SCALE = 0.75
WORDLIST_FILES = ("/usr/share/dict/words", "/usr/share/dict/american-english", "/usr/share/dict/british-english")
FONT_FILE = next((path for path in (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
) if Path(path).is_file()), None)
TRANSCRIPT_CSS = """
* { font-family: sans-serif; }
body { font-size: 11pt; line-height: 1.35; }
h1, h2, h3, h4 { font-size: 12pt; margin: 6pt 0 3pt 0; }
p, li { margin: 0 0 4pt 0; }
ul, ol { margin: 0 0 4pt 0; padding-left: 14pt; }
del, s, strike { color: #a00; text-decoration: line-through; }
sup { color: #036; }
table { border-collapse: collapse; }
td, th { border: 0.5pt solid #999; padding: 2pt; }
.warn { color: #b54708; font-size: 9pt; }
"""


def _flatten_lists(soup: BeautifulSoup) -> None:
    """Turn list items into paragraphs without synthesising markers.

    Chandra wraps mixed '1. / • / • / 2.' answers in one <ol>, so browser numbering would invent
    wrong question numbers, and <ul> plus a written '•' would show doubled bullets. Only text the
    model actually read is kept.
    """
    for listing in soup.find_all(["ol", "ul"]):
        for item in listing.find_all("li", recursive=False):
            item.name = "p"
        listing.unwrap()


def sanitise(fragment: str) -> str:
    """Keep only formatting tags from model-generated HTML; drop scripts, attributes and images."""
    soup = BeautifulSoup(fragment, "html.parser")
    for tag in soup.find_all(["script", "style", "img", "iframe", "object", "math"]):
        tag.decompose()
    _flatten_lists(soup)
    for tag in soup.find_all(True):
        if tag.name not in ALLOWED_TAGS:
            tag.unwrap()
        else:
            tag.attrs = {key: value for key, value in tag.attrs.items()
                         if key in ("colspan", "rowspan") and str(value).isdigit()}
    return str(soup).strip()


def chunk_text(fragment: str, keep_deleted: bool = True) -> str:
    soup = BeautifulSoup(fragment, "html.parser")
    _flatten_lists(soup)
    for deleted in soup.find_all(["del", "s", "strike"]):
        if keep_deleted and deleted.get_text(strip=True):
            deleted.replace_with(f"~~{deleted.get_text(' ', strip=True)}~~")
        else:
            deleted.decompose()
    for sup in soup.find_all("sup"):
        raised = sup.get_text(strip=True)
        previous = sup.previous_sibling
        if raised in ("^", "∧", "‸"):
            sup.decompose()  # caret marking an insertion point, not text
        elif (re.fullmatch(r"st|nd|rd|th", raised, re.I) and isinstance(previous, str)
              and previous.rstrip() == previous and previous[-1:].isdigit()):
            sup.replace_with(raised)
    soup.smooth()
    for block in soup.find_all(["p", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]):
        block.insert_after("\n")
    # NFKC turns circled question numbers (①) and similar glyphs into plain characters.
    text = unicodedata.normalize("NFKC", soup.get_text(" "))
    lines = [" ".join(line.split()) for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def page_chunks(chunks: list[dict], page_box: list, image_size: tuple[int, int]) -> list[dict]:
    sx = image_size[0] / max(1, page_box[2])
    sy = image_size[1] / max(1, page_box[3])
    output = []
    for chunk in chunks:
        label = str(chunk.get("label", "")).lower()
        if label in DROPPED_LABELS:
            continue
        content = chunk.get("content", "")
        text = chunk_text(content)
        if not text or SCANNER_WATERMARK.fullmatch(text):
            continue
        x0, y0, x1, y1 = chunk["bbox"]
        output.append({
            "label": label, "html": sanitise(content), "text": text,
            "plain_text": chunk_text(content, keep_deleted=False),
            "bbox": [round(x0 * sx), round(y0 * sy), round(x1 * sx), round(y1 * sy)],
        })
    return output


def slug(name: str) -> str:
    return re.sub(r"[^\w.-]+", "_", name).strip("._") or "document"


def line_contrast(image: Image.Image) -> float:
    """Row/column ink-profile contrast: >1 when writing and ruled lines run horizontally.

    Upright pages give sharply peaked row profiles (one peak per line); a page scanned sideways
    shows the same peaks in the column profile instead.
    """
    gray = image.convert("L")
    gray = gray.resize((600, max(1, round(600 * gray.height / gray.width))))
    pixels = np.asarray(gray, dtype=np.float32)
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(12)), dtype=np.float32)
    ink = pixels < local - 15
    rows, columns = ink.mean(axis=1), ink.mean(axis=0)
    row_score = rows.std() / (rows.mean() + 1e-6)
    column_score = columns.std() / (columns.mean() + 1e-6)
    return float(row_score / (column_score + 1e-6))


_WORDS: set[str] | None = None


def _wordlist() -> set[str]:
    global _WORDS
    if _WORDS is None:
        _WORDS = set()
        for path in WORDLIST_FILES:
            if Path(path).is_file():
                _WORDS = {word.strip().lower() for word in Path(path).read_text(errors="ignore").split()}
                break
    return _WORDS


def english_score(text: str) -> tuple[float, int]:
    """(share of Latin-script tokens that are dictionary words, number of Latin tokens)."""
    tokens = [token.lower() for token in re.findall(r"[A-Za-z]+", text) if len(token) > 1]
    if not tokens:
        return 0.0, 0
    words = _wordlist()
    if words:
        hits = sum(token in words for token in tokens)
    else:  # no dictionary installed: fall back to "looks like a word" (has a vowel, sane length)
        hits = sum(bool(re.search(r"[aeiouy]", token)) and len(token) <= 14 for token in tokens)
    return hits / len(tokens), len(tokens)


def repeated_lines(text: str, times: int = 4) -> bool:
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 15]
    return any(lines.count(line) >= times for line in set(lines))


def _parse_cached(chandra: Chandra, image: Image.Image, raw_dir: Path) -> tuple[list, list, list[str]]:
    """Run Chandra once (reusing an earlier dump) and retry once at lower resolution on failure."""
    warnings = []
    if not (raw_dir / "chunks.json").is_file():
        try:
            chandra.parse(image, raw_dir, require_regions=False)
        except RuntimeError as error:
            smaller = image.resize((round(image.width * RETRY_SCALE), round(image.height * RETRY_SCALE)),
                                   Image.Resampling.LANCZOS)
            chandra.parse(smaller, raw_dir, require_regions=False)
            warnings.append(f"retried at {RETRY_SCALE:.0%} resolution after: {error}")
    chunks = json.loads((raw_dir / "chunks.json").read_text(encoding="utf-8"))
    page_box = json.loads((raw_dir / "metadata.json").read_text(encoding="utf-8"))["page_box"]
    return chunks, page_box, warnings


LAYOUT_LABELS = {"page-header", "page-footer", "pageheader", "pagefooter"}


def _body_boxes(chunks: list[dict]) -> list[list[float]]:
    return [chunk["bbox"] for chunk in chunks
            if str(chunk.get("label", "")).lower().replace("_", "-") not in LAYOUT_LABELS | DROPPED_LABELS
            and chunk_text(chunk.get("content", ""))]


def infer_rotation(chunks: list[dict], page_box: list, sideways: bool) -> tuple[int, str]:
    """Clockwise turn that makes the page upright, from Chandra's reading order.

    Chandra reads rotated handwriting in the right order, so the first-to-last block direction is
    the page's "down". With a single block, writing starts at the top, so the text mass sits
    nearer the top edge.
    """
    boxes = _body_boxes(chunks)
    if not boxes:
        return 0, "no text"
    axis = 0 if sideways else 1
    extent = max(1.0, float(page_box[2 + axis]))
    centre = lambda box: (box[axis] + box[axis + 2]) / 2  # noqa: E731
    delta = centre(boxes[-1]) - centre(boxes[0])
    if len(boxes) >= 2 and abs(delta) > 0.08 * extent:
        direction, evidence = (1 if delta > 0 else -1), "reading order"
    else:
        area = [max(1.0, (box[2] - box[0]) * (box[3] - box[1])) for box in boxes]
        mass = sum(centre(box) * weight for box, weight in zip(boxes, area)) / sum(area)
        direction, evidence = (1 if mass <= extent / 2 else -1), "text position"
    if sideways:
        return (90 if direction > 0 else 270), evidence
    # Upright-looking pages are only flipped on clear evidence: several blocks read bottom to top.
    return (180 if evidence == "reading order" and delta < -0.15 * extent else 0), evidence


def rotate_box(box: list, size: tuple[float, float], rotation: int) -> list[float]:
    """Map a box on a (width, height) page through a clockwise turn of `rotation` degrees."""
    x0, y0, x1, y1 = box
    width, height = size
    if rotation == 90:
        return [height - y1, x0, height - y0, x1]
    if rotation == 180:
        return [width - x1, height - y1, width - x0, height - y0]
    if rotation == 270:
        return [y0, width - x1, y1, width - x0]
    return list(box)


def read_page(chandra: Chandra, image: Image.Image, raw_dir: Path) -> dict:
    """Transcribe one page and turn it (image and boxes) upright.

    `rotation` is the clockwise turn, in degrees, that makes the scan upright. The page is read
    once as scanned; a sideways page is recognised from its ink layout and its direction from
    Chandra's reading order, then image and boxes are rotated geometrically.
    """
    contrast = line_contrast(image)
    chunks, page_box, warnings = _parse_cached(chandra, image, raw_dir)
    rotation, evidence = infer_rotation(chunks, page_box, sideways=contrast < SIDEWAYS_RATIO)
    if rotation:
        size = (page_box[2], page_box[3])
        chunks = [{**chunk, "bbox": rotate_box(chunk["bbox"], size, rotation)} for chunk in chunks]
        if rotation != 180:
            page_box = [0, 0, page_box[3], page_box[2]]
        image = image.rotate(-rotation, expand=True)
        warnings.append(f"page was scanned {'upside down' if rotation == 180 else 'sideways'}; "
                        f"turned {rotation}° clockwise (direction from {evidence}) — check the orientation")
    text = "\n".join(chunk_text(chunk.get("content", ""), keep_deleted=False) for chunk in chunks
                     if str(chunk.get("label", "")).lower() not in DROPPED_LABELS)
    english, tokens = english_score(text)
    if not text.strip():
        warnings.append("no text detected on this page")
    elif tokens >= 20 and english < LOW_ENGLISH_RATIO:
        warnings.append(f"only {english:.0%} of words are dictionary English — check this page closely")
    if repeated_lines(text):
        warnings.append("the same line repeats several times — possible OCR loop, check the scan")
    return {"rotation": rotation, "image": image, "chunks": chunks, "page_box": page_box,
            "warnings": warnings, "english": english, "contrast": round(contrast, 2)}


def _fit_invisible_text(page: pymupdf.Page, rect: pymupdf.Rect, text: str) -> None:
    """Insert invisible text into `rect`, given in the page's displayed (rotated) coordinates."""
    font = _font()
    if not FONT_FILE:
        text = text.encode("latin-1", "replace").decode("latin-1")
    box = rect * page.derotation_matrix
    box.normalize()
    options = {"render_mode": 3, "rotate": page.rotation, **font}
    size = max(4.0, min(24.0, rect.height / max(1, text.count("\n") + 1) * 0.8))
    while size >= 2:
        if page.insert_textbox(box, text, fontsize=size, **options) >= 0:
            return
        size *= 0.85
    grown = pymupdf.Rect(rect.x0, rect.y0, rect.x1, rect.y1 + rect.height * 4) * page.derotation_matrix
    grown.normalize()
    page.insert_textbox(grown, text, fontsize=2, **options)


def prepare_scan_page(page: pymupdf.Page, rotation: int) -> None:
    """Drop any existing text layer (phone scanners add junk OCR) and turn the page upright."""
    if page.get_text("text").strip():
        page.add_redact_annot(page.rect * page.derotation_matrix)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE,
                              graphics=getattr(pymupdf, "PDF_REDACT_LINE_ART_NONE", 0))
    if rotation:
        page.set_rotation((page.rotation + rotation) % 360)


def _font() -> dict:
    return {"fontname": "dejavu", "fontfile": FONT_FILE} if FONT_FILE else {"fontname": "helv"}


def _footer(page: pymupdf.Page, text: str, left: float = 20) -> None:
    box = pymupdf.Rect(left, page.rect.height - 30, page.rect.width - 20, page.rect.height - 4)
    if not FONT_FILE:
        text = text.encode("latin-1", "replace").decode("latin-1")
    page.insert_textbox(box, text, fontsize=7, color=(0.4, 0.4, 0.4), align=pymupdf.TEXT_ALIGN_CENTER, **_font())


def _metadata(document: pymupdf.Document, title: str) -> None:
    document.set_metadata({"title": title, "author": AUTHOR, "creator": TOOL, "producer": TOOL,
                           "subject": REVIEW_NOTE})


def build_documents(source: Path, out_dir: Path, stem: str, pages: list[dict]) -> dict:
    files = {"typed_pdf": f"{stem}_typed.pdf", "side_by_side_pdf": f"{stem}_side_by_side.pdf",
             "searchable_pdf": f"{stem}_searchable.pdf", "transcript_txt": f"{stem}.txt",
             "transcript_md": f"{stem}.md"}
    header = f"{source.name} — transcribed by Chandra OCR · prepared by {AUTHOR}"
    lines_md, lines_txt = [f"# {source.name}\n", f"_{REVIEW_NOTE} Prepared by {AUTHOR}._\n"], [header, REVIEW_NOTE, ""]
    for page in pages:
        lines_md.append(f"## Page {page['page']}\n")
        lines_txt.append(f"===== Page {page['page']} =====")
        for warning in page.get("warnings", []):
            lines_md.append(f"> ⚠ {warning}\n")
            lines_txt.append(f"[warning: {warning}]")
        for chunk in page["chunks"]:
            lines_md.append(chunk["text"] + "\n")
            lines_txt.append(chunk["text"])
        lines_txt.append("")
    (out_dir / files["transcript_md"]).write_text("\n".join(lines_md), encoding="utf-8")
    (out_dir / files["transcript_txt"]).write_text("\n".join(lines_txt), encoding="utf-8")

    typed, side_by_side = pymupdf.open(), pymupdf.open()
    with pymupdf.open(source) as original:
        searchable = pymupdf.open()
        searchable.insert_pdf(original)
        for page in pages:
            scan = out_dir / page["image"]
            width, height = page["width"], page["height"]
            body = "".join(chunk["html"] for chunk in page["chunks"]) or "<p><i>(no text detected)</i></p>"
            body = "".join(f"<p class=warn>⚠ {html.escape(warning)}</p>"
                           for warning in page.get("warnings", [])) + body
            footer = f"{source.name} · page {page['page']} of {len(pages)} · prepared by {AUTHOR} · {REVIEW_NOTE}"

            target = searchable[page["page"] - 1]
            prepare_scan_page(target, page.get("rotation", 0))
            scale_x, scale_y = target.rect.width / width, target.rect.height / height
            for chunk in page["chunks"]:
                x0, y0, x1, y1 = chunk["bbox"]
                rect = pymupdf.Rect(x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y)
                if chunk["plain_text"] and not rect.is_empty:
                    _fit_invisible_text(target, rect, chunk["plain_text"])

            sheet = typed.new_page(width=595, height=842)
            sheet.insert_htmlbox(pymupdf.Rect(50, 40, 545, 805),
                                 f"<h3>{html.escape(source.name)} — page {page['page']}</h3>{body}",
                                 css=TRANSCRIPT_CSS)
            _footer(sheet, footer)

            page_height = 842.0
            scan_width = page_height * width / height
            sheet = side_by_side.new_page(width=scan_width + 520, height=page_height)
            sheet.insert_image(pymupdf.Rect(0, 0, scan_width, page_height), filename=str(scan))
            sheet.draw_line((scan_width, 0), (scan_width, page_height), color=(0.7, 0.7, 0.7))
            sheet.insert_htmlbox(pymupdf.Rect(scan_width + 20, 20, scan_width + 500, page_height - 36),
                                 f"<h3>Page {page['page']} — transcription</h3>{body}", css=TRANSCRIPT_CSS)
            _footer(sheet, footer, left=scan_width + 20)
        for document, key, title in ((searchable, "searchable_pdf", "searchable scan"),
                                     (typed, "typed_pdf", "typed transcript"),
                                     (side_by_side, "side_by_side_pdf", "scan and transcript")):
            _metadata(document, f"{source.name} — {title}")
            document.save(out_dir / files[key], garbage=3, deflate=True)
            document.close()
    return files


def transcribe(source: Path, out_dir: Path, config: Path | None = None, chandra: Chandra | None = None,
               progress: Callable[[int, int], None] | None = None, stem: str | None = None) -> dict:
    cfg = load_config(config or ROOT / "config.yaml")
    stem = stem or slug(source.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pages").mkdir(exist_ok=True)
    owns_model = chandra is None
    chandra = chandra or Chandra(cfg)
    with pymupdf.open(source) as document:
        total = document.page_count
    pages, started = [], time.time()
    try:
        for number, image in render_pdf(source, cfg.render["dpi"]):
            if progress:
                progress(number - 1, total)
            page_started = time.time()
            raw_dir = out_dir / "chandra" / f"page_{number:04d}"
            error = None
            try:
                reading = read_page(chandra, image, raw_dir)
            except Exception as failure:  # keep the rest of the script; show the scan with a warning
                error = f"{type(failure).__name__}: {failure}"
                reading = {"rotation": 0, "image": image, "chunks": [], "page_box": [0, 0, *image.size],
                           "warnings": [f"transcription failed: {error}"], "english": 0.0}
            web = reading["image"].convert("RGB")
            if web.width > WEB_IMAGE_WIDTH:
                web = web.resize((WEB_IMAGE_WIDTH, round(web.height * WEB_IMAGE_WIDTH / web.width)),
                                 Image.Resampling.LANCZOS)
            name = f"pages/page_{number:04d}.jpg"
            web.save(out_dir / name, quality=85)
            record = {"page": number, "image": name, "width": web.width, "height": web.height,
                      "rotation": reading["rotation"], "english_share": round(reading["english"], 3),
                      "warnings": reading["warnings"], "error": error,
                      "chunks": page_chunks(reading["chunks"], reading["page_box"], web.size),
                      "seconds": round(time.time() - page_started, 1)}
            (out_dir / f"pages/page_{number:04d}.html").write_text(
                "".join(chunk["html"] for chunk in record["chunks"]), encoding="utf-8")
            pages.append(record)
        if progress:
            progress(total, total)
    finally:
        if owns_model:
            chandra.close()
    if pages and all(page["error"] for page in pages):
        raise RuntimeError(f"every page failed; first error: {pages[0]['error']}")
    files = build_documents(source, out_dir, stem, pages)
    manifest = {
        "source": source.name, "source_sha256": file_hash(source), "engine": "chandra-only",
        "model": cfg.chandra["model"], "dpi": cfg.render["dpi"], "seconds": round(time.time() - started, 1),
        "prepared_by": AUTHOR, "files": files, "note": REVIEW_NOTE,
        "warnings": [f"page {page['page']}: {warning}" for page in pages for warning in page["warnings"]],
        "pages": pages,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def collect_pdfs(source: Path, work_dir: Path) -> list[Path]:
    """Return PDFs from a PDF, a folder or a ZIP (flattened to basenames, so no path traversal)."""
    if source.is_dir():
        return sorted(path for path in source.rglob("*") if path.suffix.lower() == ".pdf")
    if not zipfile.is_zipfile(source):
        return [source]
    with zipfile.ZipFile(source) as archive:
        members = [item for item in archive.infolist()
                   if not item.is_dir() and item.filename.lower().endswith(".pdf")
                   and "__MACOSX" not in item.filename and not Path(item.filename).name.startswith(".")]
        if not members:
            raise ValueError("The ZIP contains no PDF files.")
        if len(members) > MAX_ZIP_FILES:
            raise ValueError(f"The ZIP contains {len(members)} PDFs; the limit is {MAX_ZIP_FILES}.")
        if sum(item.file_size for item in members) > MAX_UNZIPPED_BYTES:
            raise ValueError("The ZIP expands to more than 2 GB.")
        work_dir.mkdir(parents=True, exist_ok=True)
        output, used = [], set()
        for item in sorted(members, key=lambda member: member.filename.lower()):
            name = Path(item.filename).name
            base, number = Path(name).stem, 2
            while name.lower() in used:
                name, number = f"{base}_{number}.pdf", number + 1
            used.add(name.lower())
            with archive.open(item) as source_file, open(work_dir / name, "wb") as target:
                shutil.copyfileobj(source_file, target)
            output.append(work_dir / name)
    return output


def transcribe_batch(source: Path, out_dir: Path, config: Path | None = None, chandra: Chandra | None = None,
                     progress: Callable[[int, int, str], None] | None = None, name: str | None = None) -> dict:
    """Transcribe every PDF in `source` and package the results (and an offline website) as a ZIP."""
    cfg = load_config(config or ROOT / "config.yaml")
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = collect_pdfs(source, out_dir.parent / f"{out_dir.name}_inputs")
    plan, used = [], set()
    for path in inputs:
        stem = slug(path.stem)
        while stem.lower() in used:
            stem += "_"
        used.add(stem.lower())
        try:
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise ValueError("password-protected PDF")
                plan.append({"path": path, "stem": stem, "pages": document.page_count, "error": None})
        except Exception as error:
            plan.append({"path": path, "stem": stem, "pages": 0, "error": f"Unreadable PDF ({type(error).__name__})"})
    total = sum(item["pages"] for item in plan)
    owns_model = chandra is None
    chandra = chandra or Chandra(cfg)
    documents, done, started = [], 0, time.time()
    try:
        for item in plan:
            entry = {"source": item["path"].name, "folder": f"documents/{item['stem']}",
                     "pages": item["pages"], "error": item["error"], "files": {}}
            if not item["error"]:
                try:
                    manifest = transcribe(
                        item["path"], out_dir / entry["folder"], config, chandra, stem=item["stem"],
                        progress=(lambda page, _, name=item["path"].name, base=done:
                                  progress(base + page, total, name)) if progress else None)
                    entry["files"] = manifest["files"]
                    entry["seconds"] = manifest["seconds"]
                    entry["warnings"] = manifest["warnings"]
                except Exception as error:  # one bad script must not sink the whole batch
                    entry["error"] = f"{type(error).__name__}: {error}"
            done += item["pages"]
            documents.append(entry)
    finally:
        if owns_model:
            chandra.close()
    batch = {"source": name or source.name, "engine": "chandra-only", "model": cfg.chandra["model"],
             "prepared_by": AUTHOR, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
             "seconds": round(time.time() - started, 1), "documents": documents, "note": REVIEW_NOTE}
    write_json(out_dir / "batch_manifest.json", batch)
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "pages", "status", "warnings", "typed_pdf", "side_by_side_pdf",
                         "searchable_pdf", "text"])
        for entry in documents:
            files = entry["files"]
            writer.writerow([entry["source"], entry["pages"], entry["error"] or "ok",
                             " | ".join(entry.get("warnings", []))] +
                            [f"{entry['folder']}/{files[key]}" if key in files else ""
                             for key in ("typed_pdf", "side_by_side_pdf", "searchable_pdf", "transcript_txt")])
    (out_dir / "index.html").write_text(static_site(out_dir, batch), encoding="utf-8")
    batch["zip"] = str(package(out_dir, f"{slug(Path(batch['source']).stem)}_transcripts"))
    return batch


def static_site(out_dir: Path, batch: dict) -> str:
    """Self-contained HTML report that works from file:// after unzipping (no server, no network)."""
    escape = html.escape
    rows, sections = [], []
    for index, entry in enumerate(batch["documents"]):
        anchor = f"doc{index}"
        if entry["error"]:
            rows.append(f"<tr><td>{escape(entry['source'])}</td><td>{entry['pages']}</td>"
                        f"<td class=err>{escape(entry['error'])}</td><td></td></tr>")
            continue
        folder, files = entry["folder"], entry["files"]
        links = " · ".join(f"<a href='{escape(folder)}/{escape(files[key])}'>{label}</a>" for key, label in (
            ("typed_pdf", "Typed PDF"), ("side_by_side_pdf", "Side-by-side PDF"),
            ("searchable_pdf", "Searchable PDF"), ("transcript_txt", "Text")))
        warned = len(entry.get("warnings", []))
        status = f"<span class=warn>ok · {warned} warning{'s' * (warned != 1)}</span>" if warned else "ok"
        rows.append(f"<tr><td><a href='#{anchor}'>{escape(entry['source'])}</a></td><td>{entry['pages']}</td>"
                    f"<td>{status}</td><td>{links}</td></tr>")
        manifest = json.loads((out_dir / folder / "manifest.json").read_text(encoding="utf-8"))
        pages = "".join(
            f"<div class=page><h3>Page {page['page']}</h3>"
            + "".join(f"<p class=warn>⚠ {escape(warning)}</p>" for warning in page.get("warnings", []))
            + f"<a href='{escape(folder)}/{page['image']}' target=_blank><img loading=lazy "
            f"src='{escape(folder)}/{page['image']}' alt='scan page {page['page']}'></a>"
            f"<div class=text>{''.join(chunk['html'] for chunk in page['chunks'])}</div></div>"
            for page in manifest["pages"])
        sections.append(f"<section id={anchor}><h2>{escape(entry['source'])}</h2><p>{links}</p>{pages}</section>")
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<meta name=author content="{AUTHOR}"><title>Transcripts — {escape(batch['source'])}</title><style>
body{{margin:0;font:15px/1.5 system-ui,sans-serif;color:#1d2939;background:#f6f7f9}}
header,footer{{background:#fff;border-bottom:1px solid #d8dde3;padding:14px 24px}}footer{{border-top:1px solid #d8dde3;color:#667085}}
main{{max-width:1500px;margin:auto;padding:16px 24px}}table{{border-collapse:collapse;background:#fff;width:100%}}
td,th{{border:1px solid #d8dde3;padding:6px 8px;text-align:left}}.err{{color:#b42318}}.warn{{color:#b54708}}
.page .warn{{grid-column:1/-1;margin:0;background:#fffaeb;border:1px solid #fedf89;border-radius:6px;padding:4px 8px}}
.page{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px;background:#fff;border:1px solid #d8dde3;border-radius:10px;padding:14px;margin:14px 0}}
.page h3{{grid-column:1/-1;margin:0;color:#667085;font-size:14px}}.page img{{width:100%;border:1px solid #d8dde3}}
.text{{font-size:16px;line-height:1.6}}.text p{{margin:0 0 6px}}del,s{{color:#b42318}}sup{{color:#175cd3}}
@media(max-width:900px){{.page{{grid-template-columns:1fr}}}}</style></head><body>
<header><h1 style="margin:0;font-size:20px">Handwritten answer-script transcripts</h1>
<div>Prepared by <b>{AUTHOR}</b> · source <b>{escape(batch['source'])}</b> · {batch['created']} · Chandra OCR ({escape(batch['model'])})</div></header>
<main><p><b>{REVIEW_NOTE}</b> <del>Struck-out</del> words are kept and marked; inserted words appear where marked.</p>
<table><tr><th>Document</th><th>Pages</th><th>Status</th><th>Downloads</th></tr>{''.join(rows)}</table>
{''.join(sections)}</main><footer>© {AUTHOR} · E-HAR transcription · generated offline with Chandra OCR</footer></body></html>"""


def package(out_dir: Path, root: str) -> Path:
    """ZIP the deliverables (raw Chandra dumps excluded) next to the output folder, under `root/`."""
    target = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out_dir.rglob("*")):
            relative = path.relative_to(out_dir)
            if path.is_file() and "chandra" not in relative.parts:
                archive.write(path, Path(root) / relative)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path, help="PDF, ZIP of PDFs, or folder of PDFs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    result = transcribe_batch(args.source, args.output, args.config,
                              progress=lambda done, total, name: print(f"[{done}/{total}] {name}", flush=True))
    failed = [entry for entry in result["documents"] if entry["error"]]
    print(f"{len(result['documents']) - len(failed)} transcribed, {len(failed)} failed, {result['seconds']}s")
    for entry in failed:
        print("FAILED", entry["source"], entry["error"])
    print("Website:", args.output / "index.html")
    print("ZIP:", result["zip"])
