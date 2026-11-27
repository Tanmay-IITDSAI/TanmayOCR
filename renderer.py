from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image


def parse_pages(selection: str | None, count: int) -> list[int]:
    if selection is None:
        return list(range(1, count + 1))
    result: set[int] = set()
    for part in selection.split(","):
        bounds = [int(value) for value in part.strip().split("-")]
        if len(bounds) == 1:
            start = end = bounds[0]
        elif len(bounds) == 2:
            start, end = bounds
        else:
            raise ValueError(f"Invalid page range: {part!r}")
        if start < 1 or end < start or end > count:
            raise ValueError(f"Pages must be within 1-{count}: {part!r}")
        result.update(range(start, end + 1))
    if not result:
        raise ValueError("Select at least one page.")
    return sorted(result)


def render_pdf(
    path: Path, dpi: int = 300, pages: str | None = None
) -> Iterator[tuple[int, Image.Image]]:
    if dpi < 300:
        raise ValueError("Use >=300 DPI for handwritten scripts.")
    with pdfium.PdfDocument(str(path)) as document:
        document.init_forms()
        for number in parse_pages(pages, len(document)):
            page = document[number - 1]
            try:
                # Flatten annotations and widgets into the disposable in-memory document.
                status = pdfium.raw.FPDFPage_Flatten(page.raw, pdfium.raw.FLAT_NORMALDISPLAY)
                if status == pdfium.raw.FLATTEN_FAIL:
                    raise RuntimeError(f"PDF flattening failed on page {number}.")
                bitmap = page.render(scale=dpi / 72, draw_annots=True, may_draw_forms=True)
                try:
                    image = bitmap.to_pil().convert("RGB").copy()
                finally:
                    bitmap.close()
            finally:
                page.close()
            yield number, image
