from __future__ import annotations

import json
import math
import re

from common import Settings, resolve_path
from ellmw_llm import edit_distance


def calibrate(score: float, artifact: dict | None) -> float:
    if artifact is None:
        return score
    value = min(1 - 1e-7, max(1e-7, score))
    logit = math.log(value / (1 - value))
    return 1 / (1 + math.exp(-max(-60, min(60, artifact["slope"] * logit + artifact["intercept"]))))


def load_calibration(cfg: Settings, checkpoint_hash: str, test_writer: str) -> dict | None:
    location = cfg.confidence["calibration_file"]
    if location is None:
        return None
    artifact = json.loads(resolve_path(location).read_text(encoding="utf-8"))
    if artifact["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError("Calibration was fitted for a different checkpoint.")
    if test_writer in artifact["validation_writers"]:
        raise ValueError("Test writer overlaps calibration writers.")
    return artifact


def make_block(
    *, text: str, raw: str, words: list[dict], region_box: tuple,
    page: int, chandra_text: str | None, verified: bool, correction: dict,
    cfg: Settings, calibration: dict | None,
) -> dict:
    agreement = None
    if chandra_text is not None:
        agreement = max(0.0, 1 - edit_distance(raw.split(), chandra_text.split())
                        / max(1, len(chandra_text.split())))
    for word in words:
        word["raw_confidence"] = word["confidence"]
        word["confidence"] = calibrate(word["confidence"], calibration)
        word["needs_review"] = (
            word["confidence"] < cfg.confidence["review_threshold"]
            or calibration is None or not verified or correction["accepted"]
        )
    confidence = sum(word["confidence"] for word in words) / len(words) if words else 0.0
    return {
        "page": page, "text": text, "raw_text": raw,
        "confidence": confidence,
        "confidence_kind": "calibrated_ctc_proxy" if calibration else "uncalibrated_ctc_proxy",
        "needs_review": (
            calibration is None or not verified or correction["accepted"] or not words
            or confidence < cfg.confidence["review_threshold"]
            or (agreement is not None and agreement < cfg.confidence["review_threshold"])
        ),
        "bounding_box": region_box, "words": words, "chandra_text": chandra_text,
        "cross_engine_agreement": agreement, "handwriting_verified": verified,
        "correction": correction,
    }


def reconstruct(student_id: str, script_id: str, blocks: list[dict]) -> dict:
    questions: list[dict] = []
    current: dict | None = None
    # Unmarked continuations remain attached across pages; no invented question numbers.
    pattern = re.compile(r"^\s*(?:(?:Q(?:uestion)?|Ans(?:wer)?)\s*\.?\s*(\d+[a-z]?)\b|(\d+)\s*[.)])",
                         re.IGNORECASE)
    for block in blocks:
        match = pattern.match(block["raw_text"])
        number = next((group for group in match.groups() if group), None) if match else None
        if current is None or (number is not None and number != current["question_number"]):
            current = {"question_number": number, "answer_blocks": []}
            questions.append(current)
        current["answer_blocks"].append(block)
    return {
        "student_id": student_id, "script_id": script_id,
        "questions": questions, "question_segmentation_method": "leading_number_heuristic",
        "question_segmentation_needs_review": True,
    }
