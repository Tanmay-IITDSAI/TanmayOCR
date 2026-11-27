from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from PIL import Image, ImageDraw

from chandra_wrapper import Chandra
from common import ROOT, Region, Settings, file_hash, load_config, resolve_path, write_json
from ellmw_htr import ELLMWRecognizer
from ellmw_llm import LocalCorrector
from ellmw_preprocess import segment_word_images
from reconstructor import load_calibration, make_block, reconstruct
from renderer import render_pdf
from router import inspect_page

LOG = logging.getLogger(__name__)


def recognize_regions(recognizer: ELLMWRecognizer, image: Image.Image,
                      regions: list[Region], page: int, cfg: Settings,
                      calibration: dict | None) -> list[dict]:
    blocks = []
    for region in regions:
        words = recognizer.recognize(image.crop(region.bbox), region.bbox[:2])
        lines: dict[int, list[str]] = {}
        for word in words:
            lines.setdefault(word["line"], []).append(word["text"])
        raw = "\n".join(" ".join(line) for line in lines.values())
        correction = {"text": raw, "candidate": None, "accepted": False, "reason": "pending"}
        blocks.append(make_block(
            text=raw, raw=raw, words=words, region_box=region.bbox, page=page,
            chandra_text=region.text if region.text else None,
            verified=region.handwriting_verified, correction=correction,
            cfg=cfg, calibration=calibration,
        ))
    return blocks


def save_overlay(image: Image.Image, regions: list[Region], path: Path) -> None:
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for region in regions:
        draw.rectangle(region.bbox, outline="red", width=4)
        draw.text(region.bbox[:2], region.label, fill="red")
    preview.thumbnail((1200, 1600))
    preview.save(path)


def run(
    pdf: str | Path, *, mode: str = "inspect", pages: str | None = None,
    student_id: str = "sample-writer-001", output: str | Path = ROOT / "outputs",
    config: str | Path = ROOT / "config.yaml", variant: str = "adaptive",
    dpi: int | None = None, regions_file: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> Path:
    if mode not in {"inspect", "chandra", "prepare-labels", "hybrid", "ellmw"}:
        raise ValueError(f"Unknown mode: {mode}")
    if variant not in {"adaptive", "layout-first"}:
        raise ValueError(f"Unknown variant: {variant}")
    cfg = load_config(config)
    if dpi is not None:
        cfg.render["dpi"] = dpi
        cfg = Settings.model_validate(cfg.model_dump())
    source = Path(pdf).expanduser().resolve(strict=True)
    digest = file_hash(source)
    reviewed_regions = None
    if regions_file is not None:
        reviewed_regions = json.loads(Path(regions_file).read_text(encoding="utf-8"))
        if (reviewed_regions.get("verified") is not True
                or reviewed_regions["source_sha256"] != digest
                or reviewed_regions["dpi"] != cfg.render["dpi"]):
            raise ValueError("Reviewed regions must be verified and match this PDF hash and DPI.")
    script_id = digest[:16]
    directory = Path(output).resolve() / script_id / f"{mode}-{variant}"
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {directory}. Use --output.")
    recognizer = None
    checkpoint_hash, calibration = None, None
    if mode in {"hybrid", "ellmw"}:
        checkpoint = resolve_path(checkpoint or cfg.ellmw["checkpoint"])
        recognizer = ELLMWRecognizer(cfg, checkpoint)
        metadata = recognizer.metadata
        if student_id in metadata["train_writers"] or student_id in metadata["validation_writers"]:
            LOG.warning("This writer was used during model development; not an unseen-writer test.")
        checkpoint_hash = file_hash(checkpoint)
        calibration = load_calibration(cfg, checkpoint_hash, student_id)
    directory.mkdir(parents=True, exist_ok=True)
    chandra = Chandra(cfg)
    all_blocks, page_reports, eval_predictions, references, labels = [], [], [], [], []
    region_templates = {}
    run_report = {
        "status": "running", "source_pdf": str(source), "source_sha256": digest,
        "student_id": student_id, "script_id": script_id, "mode": mode, "variant": variant,
        "configuration": cfg.model_dump(), "checkpoint_sha256": checkpoint_hash,
        "checkpoint": str(checkpoint) if recognizer else None,
        "model_provenance": recognizer.metadata.get("provenance") if recognizer else None,
        "train_writers": recognizer.metadata["train_writers"] if recognizer else [],
        "validation_writers": recognizer.metadata["validation_writers"] if recognizer else [],
        "accuracy_verified": False,
        "reviewed_regions_sha256": file_hash(Path(regions_file)) if regions_file else None,
    }
    write_json(directory / "run.json", run_report)
    try:
        for number, image in render_pdf(source, cfg.render["dpi"], pages):
            start = time.perf_counter()
            page_dir = directory / f"page_{number:04d}"
            page_dir.mkdir()
            image.save(page_dir / "render.png")
            inspection = inspect_page(source, number, image, cfg)
            route = inspection["route"]
            if (variant == "layout-first" or mode in {"chandra", "prepare-labels"}
                    or reviewed_regions is not None):
                route = "A" if inspection["native_text_chars"] else "D"
            if mode == "ellmw":
                route = "C"
            inspection["selected_route"] = route
            blocks, regions, attempts = [], [], []
            if mode != "inspect":
                if route == "C" and recognizer is not None:
                    whole_page = Region(bbox=(0, 0, image.width, image.height), label="text")
                    blocks = recognize_regions(
                        recognizer, image, [whole_page], number, cfg, calibration
                    )
                    confidences = [word["confidence"] for block in blocks for word in block["words"]]
                    average = sum(confidences) / len(confidences) if confidences else 0.0
                    attempts.append({"route": "C", "confidence": average, "blocks": blocks})
                    if average < cfg.confidence["fallback_threshold"]:
                        route = "D"
                        inspection["fallback_triggered"] = True
                        LOG.warning("Page %s: Route C confidence %.3f; rerouting to Chandra.",
                                    number, average)
                if route != "C":
                    regions, markdown = chandra.parse(image, page_dir / "chandra")
                    region_templates[str(number)] = [
                        {**region.model_dump(), "include": True} for region in regions
                    ]
                    if reviewed_regions is not None:
                        if str(number) not in reviewed_regions["pages"]:
                            raise ValueError(f"No reviewed region annotations for page {number}.")
                        regions = [
                            Region.model_validate(item) for item in reviewed_regions["pages"][str(number)]
                            if item.get("include") is True
                        ]
                        if any(not region.handwriting_verified for region in regions):
                            raise ValueError("All included reviewed regions must be verified handwriting.")
                        if any(not (0 <= region.bbox[0] < region.bbox[2] <= image.width
                                    and 0 <= region.bbox[1] < region.bbox[3] <= image.height)
                               for region in regions):
                            raise ValueError("Reviewed region bounds must be within the rendered page.")
                    save_overlay(image, regions, page_dir / "layout_preview.png")
                    if recognizer is not None:
                        blocks = recognize_regions(
                            recognizer, image, regions, number, cfg, calibration
                        )
                if mode == "prepare-labels":
                    for region_index, region in enumerate(regions):
                        crop = image.crop(region.bbox)
                        for word_index, (line, box, word_image) in enumerate(
                                segment_word_images(crop, cfg.preprocess)):
                            word_id = f"{script_id}:p{number}:r{region_index}:w{word_index}"
                            name = f"r{region_index:03d}_w{word_index:04d}.png"
                            crop_path = page_dir / "word_crops" / name
                            crop_path.parent.mkdir(exist_ok=True)
                            word_image.save(crop_path)
                            labels.append({
                                "id": word_id, "student_id": student_id, "split": "unassigned",
                                "image": str(crop_path), "text": "", "verified": False,
                                "page": number, "line": line, "region": region_index,
                                "handwriting_verified": region.handwriting_verified,
                                "source_sha256": digest,
                            })
                write_json(page_dir / "regions.json", [region.model_dump() for region in regions])
            inspection["final_route"] = route
            inspection["recognition_seconds"] = time.perf_counter() - start
            write_json(page_dir / "inspection.json", inspection)
            write_json(page_dir / "attempts.json", attempts)
            page_reports.append(inspection)
            all_blocks.extend(blocks)
            prediction_text = "\n\n".join(block["text"] for block in blocks)
            if mode in {"chandra", "prepare-labels"}:
                prediction_text = markdown
            if mode != "inspect":
                eval_predictions.append({
                    "id": f"{script_id}:p{number}", "student_id": student_id,
                    "text": prediction_text, "route": route,
                    "seconds": inspection["recognition_seconds"], "page": number,
                    "train_writers": run_report["train_writers"],
                    "validation_writers": run_report["validation_writers"],
                    "engine": "ellmw" if recognizer else "chandra_only",
                    "checkpoint_sha256": checkpoint_hash,
                    "words": [word for block in blocks for word in block["words"]],
                    "segments": [{"question_number": question["question_number"],
                                  "page": block["page"], "bounding_box": block["bounding_box"]}
                                 for question in reconstruct(student_id, script_id, blocks)["questions"]
                                 for block in question["answer_blocks"]],
                })
                references.append({
                    "id": f"{script_id}:p{number}", "student_id": student_id,
                    "split": "test", "text": "", "verified": False,
                    "question_type": "unannotated", "complex_layout": None, "segments": None,
                })
            LOG.info("Page %s complete: route %s, %.1f seconds",
                     number, route, inspection["recognition_seconds"])
    except (RuntimeError, ValueError, OSError, ImportError, KeyError, TypeError) as error:
        run_report.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(directory / "run.json", run_report)
        raise
    finally:
        chandra.close()
    if recognizer is not None:
        corrector = LocalCorrector(cfg.llm, cfg.ellmw["device"])
        try:
            for block in all_blocks:
                correction = corrector.correct(block["raw_text"])
                block["text"], block["correction"] = correction["text"], correction
                if correction["accepted"]:
                    block["needs_review"] = True
                    for word in block["words"]:
                        word["needs_review"] = True
            for prediction in eval_predictions:
                page_blocks = [block for block in all_blocks if block["page"] == prediction["page"]]
                prediction["raw_text"] = prediction["text"]
                prediction["text"] = "\n\n".join(block["text"] for block in page_blocks)
        except (RuntimeError, ValueError, OSError, ImportError, KeyError, TypeError) as error:
            run_report.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(directory / "run.json", run_report)
            raise
        finally:
            corrector.close()
        structured = reconstruct(student_id, script_id, all_blocks)
        for prediction in eval_predictions:
            prediction["segments"] = [
                {"question_number": question["question_number"], "page": block["page"],
                 "bounding_box": block["bounding_box"]}
                for question in structured["questions"] for block in question["answer_blocks"]
                if block["page"] == prediction["page"]
            ]
        write_json(directory / "transcription.json", structured)
        (directory / "transcription.txt").write_text(
            "\n\n".join(block["text"] for block in all_blocks), encoding="utf-8"
        )
    for name, records in (
        ("predictions.jsonl", eval_predictions), ("references.template.jsonl", references),
        ("labels.template.jsonl", labels),
    ):
        if records:
            (directory / name).write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
    if region_templates:
        write_json(directory / "regions.review.template.json", {
            "source_sha256": digest, "dpi": cfg.render["dpi"], "verified": False,
            "pages": region_templates,
        })
    run_report.update(
        status="complete", pages=page_reports,
        calibration_applied=calibration is not None,
        warning=(
            "Chandra-only output, not ELLMW recognition. No accuracy claim without manual references."
            if recognizer is None else
            "ELLMW-inspired implementation; generic text regions and all Q/A boundaries need review."
        ),
    )
    write_json(directory / "run.json", run_report)
    LOG.info("Saved run to %s", directory)
    return directory


def cli() -> None:
    parser = argparse.ArgumentParser(description="Local E-HAR research runner.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--mode", choices=["inspect", "chandra", "prepare-labels", "hybrid", "ellmw"],
                        default="inspect")
    parser.add_argument("--variant", choices=["adaptive", "layout-first"], default="adaptive")
    parser.add_argument("--pages", help="1-based pages, e.g. 1-3,5")
    parser.add_argument("--student-id", default="sample-writer-001", help="Use a stable pseudonymous writer ID.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--dpi", type=int)
    parser.add_argument("--regions-file", type=Path,
                        help="Manually verified handwriting regions matching the PDF hash and DPI.")
    parser.add_argument("--checkpoint", type=Path,
                        help="ELLMW checkpoint (default: config ellmw.checkpoint).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(**vars(args))


if __name__ == "__main__":
    cli()
