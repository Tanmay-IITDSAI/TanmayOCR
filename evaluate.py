from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from common import ROOT, load_config, write_json
from ellmw_llm import edit_distance


def read_jsonl(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not records:
        raise ValueError(f"No records in {path}")
    return records


def index_records(records: list[dict]) -> dict[str, dict]:
    indexed = {record["id"]: record for record in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate record IDs.")
    return indexed


def text_counts(reference: str, hypothesis: str) -> dict:
    ref_words, hyp_words = reference.split(), hypothesis.split()
    ref_chars, hyp_chars = " ".join(ref_words), " ".join(hyp_words)
    missed = len(ref_words) - sum((Counter(ref_words) & Counter(hyp_words)).values())
    return {
        "word_edits": edit_distance(ref_words, hyp_words), "reference_words": len(ref_words),
        "character_edits": edit_distance(ref_chars, hyp_chars), "reference_characters": len(ref_chars),
        "bow_missed_words": missed,
    }


def aggregate(records: list[dict]) -> dict:
    totals = {key: sum(record[key] for record in records) for key in
              ("word_edits", "reference_words", "character_edits",
               "reference_characters", "bow_missed_words")}
    wer = totals["word_edits"] / totals["reference_words"] if totals["reference_words"] else None
    cer = (totals["character_edits"] / totals["reference_characters"]
           if totals["reference_characters"] else None)
    return {
        **totals, "wer": wer, "cer": cer,
        "word_accuracy_1_minus_wer": 1 - wer if wer is not None else None,
        "character_accuracy_1_minus_cer": 1 - cer if cer is not None else None,
        "paper_bow_wer": (totals["bow_missed_words"] / totals["reference_words"]
                          if totals["reference_words"] else None),
    }


def aligned_confidences(reference: str, words: list[dict]) -> list[dict]:
    expected = reference.split()
    predicted = [word for word in words if word["text"].strip()]
    actual = [word["text"] for word in predicted]
    matrix = [[0] * (len(actual) + 1) for _ in range(len(expected) + 1)]
    for i in range(len(expected) + 1):
        matrix[i][0] = i
    for j in range(len(actual) + 1):
        matrix[0][j] = j
    for i, left in enumerate(expected, 1):
        for j, right in enumerate(actual, 1):
            matrix[i][j] = min(matrix[i - 1][j] + 1, matrix[i][j - 1] + 1,
                               matrix[i - 1][j - 1] + (left != right))
    samples = []
    i, j = len(expected), len(actual)
    while i or j:
        if i and j and matrix[i][j] == matrix[i - 1][j - 1] + (expected[i - 1] != actual[j - 1]):
            samples.append({"confidence": predicted[j - 1].get("raw_confidence", predicted[j - 1]["confidence"]),
                            "reported_confidence": predicted[j - 1]["confidence"],
                            "correct": int(expected[i - 1] == actual[j - 1])})
            i, j = i - 1, j - 1
        elif j and matrix[i][j] == matrix[i][j - 1] + 1:
            samples.append({"confidence": predicted[j - 1].get("raw_confidence", predicted[j - 1]["confidence"]),
                            "reported_confidence": predicted[j - 1]["confidence"],
                            "correct": 0})
            j -= 1
        else:
            i -= 1
    return list(reversed(samples))


def expected_calibration_error(samples: list[dict], bins: int = 10) -> float | None:
    if bins < 1:
        raise ValueError("ECE needs at least one bin.")
    if not samples:
        return None
    groups: dict[int, list[dict]] = defaultdict(list)
    for sample in samples:
        score = sample["confidence"]
        if not math.isfinite(score) or not 0 <= score <= 1 or sample["correct"] not in (0, 1):
            raise ValueError("ECE requires finite [0,1] scores and binary correctness.")
        groups[min(bins - 1, int(score * bins))].append(sample)
    return sum(
        abs(sum(row["confidence"] - row["correct"] for row in group) / len(group))
        * len(group) / len(samples) for group in groups.values()
    )


def iou(left: list, right: list) -> float:
    intersection = max(0, min(left[2], right[2]) - max(left[0], right[0])) * max(
        0, min(left[3], right[3]) - max(left[1], right[1])
    )
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0


def segment_counts(reference: list[dict], prediction: list[dict], threshold: float) -> dict:
    matched: dict[int, int] = {}

    def assign(index: int, seen: set[int]) -> bool:
        for other, candidate in enumerate(prediction):
            if other in seen:
                continue
            expected = reference[index]
            if (expected["page"] != candidate["page"]
                    or str(expected["question_number"]) != str(candidate["question_number"])
                    or iou(expected["bounding_box"], candidate["bounding_box"]) < threshold):
                continue
            seen.add(other)
            if other not in matched or assign(matched[other], seen):
                matched[other] = index
                return True
        return False

    for index in range(len(reference)):
        assign(index, set())
    return {"true_positive": len(matched), "reference": len(reference), "predicted": len(prediction)}


def evaluate(references: list[dict], predictions: list[dict], cfg: dict,
             split: str = "test") -> tuple[dict, list[dict]]:
    refs, preds = index_records(references), index_records(predictions)
    if refs.keys() != preds.keys():
        raise ValueError(f"Unmatched IDs: reference-only={sorted(refs.keys() - preds.keys())}, "
                         f"prediction-only={sorted(preds.keys() - refs.keys())}")
    counts, word_samples, segmentation = [], [], []
    writers, question_types, routes = defaultdict(list), defaultdict(list), defaultdict(list)
    misroutes, annotated_routes, leakage = 0, 0, []
    for key, reference in refs.items():
        prediction = preds[key]
        if reference.get("verified") is not True:
            raise ValueError(f"{key}: reference must be manually verified, not an empty template.")
        if reference.get("split") != split:
            raise ValueError(f"{key}: expected reference split={split}.")
        writer = reference["student_id"]
        if not writer or prediction["student_id"] != writer:
            raise ValueError(f"{key}: missing or mismatched writer ID.")
        forbidden = set(prediction.get("train_writers", []))
        if split == "test":
            forbidden.update(prediction.get("validation_writers", []))
        if writer in forbidden:
            leakage.append(writer)
        row = text_counts(reference["text"], prediction["text"])
        counts.append(row)
        writers[writer].append(row)
        question_types[reference.get("question_type", "unannotated")].append(row)
        routes[prediction["route"]].append(prediction["seconds"])
        if reference.get("complex_layout") is not None:
            annotated_routes += 1
            misroutes += int(bool(reference["complex_layout"]) and prediction["route"] == "C")
        if reference.get("segments") is not None:
            segmentation.append(segment_counts(
                reference["segments"], prediction.get("segments", []),
                cfg["segmentation_iou_threshold"],
            ))
        for sample in aligned_confidences(reference["text"], prediction.get("words", [])):
            word_samples.append({
                **sample, "student_id": writer, "id": key, "split": split,
                "confidence_stage": "raw_ctc_before_llm",
                "checkpoint_sha256": prediction.get("checkpoint_sha256"),
            })
    if leakage:
        raise ValueError(f"Writer leakage invalidates held-out evaluation: {sorted(set(leakage))}")
    metrics = aggregate(counts)
    observed = (metrics["word_accuracy_1_minus_wer"] is not None
                and metrics["word_accuracy_1_minus_wer"] >= cfg["word_accuracy_target"])
    provenance = all(
        prediction.get("engine") == "ellmw"
        and prediction.get("train_writers") and prediction.get("validation_writers")
        for prediction in predictions
    )
    seg_f1 = None
    if segmentation:
        tp = sum(row["true_positive"] for row in segmentation)
        denominator = sum(row["reference"] + row["predicted"] for row in segmentation)
        seg_f1 = 2 * tp / denominator if denominator else 1.0
    return {
        **metrics, "normalization": "Whitespace only; preserve case and punctuation.",
        "bow_definition": "Paper's multiset recall error; does NOT penalize insertions. WER is authoritative.",
        "observed_word_target_met": bool(observed),
        "unseen_writer_ellmw_target_met": bool(observed and provenance and split == "test"),
        "evaluation_split": split, "writer_count": len(writers),
        "per_writer": {key: aggregate(value) for key, value in writers.items()},
        "per_question_type": {key: aggregate(value) for key, value in question_types.items()},
        "segmentation_f1": seg_f1, "segmentation_annotated_pages": len(segmentation),
        "character_target_met": (metrics["character_accuracy_1_minus_cer"] >= cfg["character_accuracy_target"]
                                 if metrics["character_accuracy_1_minus_cer"] is not None else None),
        "segmentation_target_met": seg_f1 >= cfg["segmentation_f1_target"] if seg_f1 is not None else None,
        "ece_raw_words": expected_calibration_error(word_samples, cfg["ece_bins"]),
        "ece_reported_words": expected_calibration_error(
            [{**sample, "confidence": sample["reported_confidence"]} for sample in word_samples],
            cfg["ece_bins"],
        ),
        "ece_word_count": len(word_samples),
        "misrouting_rate": misroutes / annotated_routes if annotated_routes else None,
        "routing_annotated_pages": annotated_routes,
        "latency_by_route_seconds": {
            key: {"mean": sum(values) / len(values), "pages": len(values)}
            for key, values in routes.items()
        },
        "limitations": [
            "Null metrics mean missing annotations or undefined denominators, not zero error.",
            "ECE excludes reference deletions (there is no predicted confidence for a deleted word).",
            "One writer cannot establish generalization across a student population.",
        ],
    }, word_samples


def cross_engine_agreement(run_dir: Path) -> dict:
    """ELLMW (raw and LLM-corrected) vs Chandra text for a hybrid run.

    Chandra is not ground truth: this measures agreement between two engines, not accuracy.
    """
    structured = json.loads((run_dir / "transcription.json").read_text(encoding="utf-8"))
    blocks = [block for question in structured["questions"] for block in question["answer_blocks"]
              if block.get("chandra_text")]
    result: dict = {"blocks": len(blocks), "note": "Agreement with Chandra, NOT accuracy."}
    for key in ("raw_text", "text"):
        per_page: dict[int, list[dict]] = defaultdict(list)
        for block in blocks:
            per_page[block["page"]].append(text_counts(block["chandra_text"], block[key]))
        name = "ellmw_raw" if key == "raw_text" else "ellmw_llm_corrected"
        result[name] = aggregate([row for rows in per_page.values() for row in rows])
        result[name]["per_page"] = {page: aggregate(rows) for page, rows in sorted(per_page.items())}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate against manually verified held-out references.")
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    parser.add_argument("--split", choices=["test", "validation"], default="test")
    parser.add_argument("--word-scores", type=Path)
    args = parser.parse_args()
    report, samples = evaluate(
        read_jsonl(args.references), read_jsonl(args.predictions),
        load_config(args.config).evaluation, args.split,
    )
    write_json(args.output, report)
    if args.word_scores is not None:
        args.word_scores.parent.mkdir(parents=True, exist_ok=True)
        args.word_scores.write_text("".join(json.dumps(row) + "\n" for row in samples), encoding="utf-8")
    print(json.dumps(report, indent=2))
