from __future__ import annotations

import argparse
from pathlib import Path

import torch

from common import file_hash, write_json
from ellmw_htr import load_checkpoint
from evaluate import read_jsonl


def fit(samples: list[dict], checkpoint: Path) -> dict:
    _, metadata = load_checkpoint(checkpoint, "cpu")
    writers = sorted({sample["student_id"] for sample in samples})
    if not samples or any(sample.get("split") != "validation" for sample in samples):
        raise ValueError("Fit calibration only on manually scored validation words, never test words.")
    digest = file_hash(checkpoint)
    if any(sample.get("checkpoint_sha256") != digest
           or sample.get("confidence_stage") != "raw_ctc_before_llm" for sample in samples):
        raise ValueError("Calibration scores must come from this checkpoint's raw CTC predictions.")
    if not set(writers) <= set(metadata["validation_writers"]):
        raise ValueError("Calibration writers must belong to checkpoint validation writers.")
    if set(writers) & set(metadata["train_writers"]):
        raise ValueError("Calibration writers overlap training writers.")
    if {sample["correct"] for sample in samples} != {0, 1}:
        raise ValueError("Calibration requires both correct and incorrect validation predictions.")
    scores = torch.tensor([sample["confidence"] for sample in samples], dtype=torch.float64)
    if not torch.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Confidence values must be finite probabilities.")
    inputs = torch.logit(scores.clamp(1e-7, 1 - 1e-7))
    labels = torch.tensor([sample["correct"] for sample in samples], dtype=torch.float64)
    slope = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    intercept = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([slope, intercept], max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            slope * inputs + intercept, labels
        ) + 0.001 * ((slope - 1) ** 2 + intercept ** 2)
        loss.backward()
        return loss

    optimizer.step(closure)
    return {
        "method": "regularized_logistic_word_confidence",
        "slope": float(slope.detach()), "intercept": float(intercept.detach()),
        "checkpoint_sha256": digest, "validation_writers": writers,
        "sample_count": len(samples), "confidence_stage": "raw_ctc_before_llm",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit word confidence calibration on validation only.")
    parser.add_argument("samples", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, fit(read_jsonl(args.samples), args.checkpoint))
