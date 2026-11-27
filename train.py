from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import ROOT, file_hash, load_config
from ellmw_htr import ARCHITECTURE, ELLMWCRNN, decode_ctc
from ellmw_llm import edit_distance
from ellmw_preprocess import prepare_word


def read_labels(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate crop IDs in manifest.")
    for row in rows:
        if row.get("verified") is not True or row.get("handwriting_verified") is not True:
            raise ValueError(f"{row['id']}: manually verify both transcription and handwriting.")
        if not row.get("student_id") or not row.get("text", "").strip():
            raise ValueError(f"{row['id']}: writer ID and non-empty word transcript required.")
        if len(row["text"].split()) != 1:
            raise ValueError(f"{row['id']}: expected a single segmented word, not a line.")
        if row.get("split") not in {"train", "validation", "test"}:
            raise ValueError(f"{row['id']}: assign split=train/validation/test by writer.")
        image = Path(row["image"])
        row["image"] = str(image if image.is_absolute() else path.parent / image)
    return rows


def validate_writer_splits(rows: list[dict]) -> dict[str, list[str]]:
    writers: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
    for row in rows:
        writers[row["split"]].add(row["student_id"])
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = writers[left] & writers[right]
        if overlap:
            raise ValueError(f"Writer leakage between {left} and {right}: {sorted(overlap)}")
    if not writers["train"] or not writers["validation"]:
        raise ValueError("At least two distinct writers are needed for training and validation.")
    return {key: sorted(value) for key, value in writers.items()}


class WordDataset(Dataset):
    def __init__(self, rows: list[dict], alphabet: str, config: dict):
        self.rows, self.alphabet, self.config = rows, alphabet, config
        self.encoding = {character: index + 1 for index, character in enumerate(alphabet)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.rows[index]
        with Image.open(row["image"]) as image:
            tensor = torch.from_numpy(prepare_word(image, self.config))
        text = row["text"]
        missing = set(text) - set(self.alphabet)
        if missing:
            raise ValueError(f"{row['id']}: characters absent from training alphabet: {missing}")
        labels = torch.tensor([self.encoding[character] for character in text], dtype=torch.long)
        required_steps = len(text) + sum(left == right for left, right in zip(text, text[1:]))
        if required_steps > 32:
            raise ValueError(f"{row['id']}: word exceeds the 32-step CTC capacity.")
        return tensor, labels, text


def collate(items: list[tuple]) -> tuple:
    tensors, labels, texts = zip(*items)
    return torch.stack(tensors), torch.cat(labels), torch.tensor([len(label) for label in labels]), texts


def train(manifest: Path, config: Path, output: Path, epochs: int | None = None) -> Path:
    cfg = load_config(config)
    rows = read_labels(manifest)
    writers = validate_writer_splits(rows)
    seed = cfg.training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    training = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    # Never derive the alphabet, weights or model selection from test labels.
    alphabet = "".join(sorted({character for row in training for character in row["text"]}))
    train_loader = DataLoader(
        WordDataset(training, alphabet, cfg.preprocess), batch_size=cfg.training["batch_size"],
        shuffle=True, collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        WordDataset(validation, alphabet, cfg.preprocess), batch_size=cfg.training["batch_size"],
        collate_fn=collate,
    )
    model = ELLMWCRNN(len(alphabet) + 1).to(cfg.ellmw["device"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training["learning_rate"])
    loss_function = nn.CTCLoss(blank=0, zero_infinity=False)
    best_cer, history = float("inf"), []
    count = epochs if epochs is not None else cfg.training["epochs"]
    if count < 1:
        raise ValueError("epochs must be positive.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(count):
        model.train()
        losses = []
        for images, labels, lengths, _ in train_loader:
            optimizer.zero_grad()
            predictions = model(images.to(cfg.ellmw["device"]))
            time_lengths = torch.full((images.size(0),), predictions.size(0), dtype=torch.long)
            loss = loss_function(predictions, labels.to(cfg.ellmw["device"]), time_lengths, lengths)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite CTC loss; inspect segmentation and transcript lengths.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        errors, characters, word_errors, word_count = 0, 0, 0, 0
        with torch.inference_mode():
            for images, _, _, texts in validation_loader:
                hypotheses = decode_ctc(model(images.to(cfg.ellmw["device"])), alphabet)
                for text, (hypothesis, _) in zip(texts, hypotheses):
                    errors += edit_distance(text, hypothesis)
                    characters += len(text)
                    word_errors += int(text != hypothesis)
                    word_count += 1
        cer = errors / characters
        record = {"epoch": epoch + 1, "train_loss": sum(losses) / len(losses),
                  "validation_cer": cer, "validation_word_error_rate": word_errors / word_count}
        history.append(record)
        print(json.dumps(record), flush=True)
        if cer < best_cer:
            best_cer = cer
            torch.save({
                "architecture": ARCHITECTURE, "alphabet": alphabet,
                "state_dict": model.state_dict(), "train_writers": writers["train"],
                "validation_writers": writers["validation"], "validation_cer": cer,
                "preprocess": cfg.preprocess, "epoch": epoch + 1,
                "provenance": {"manifest_sha256": file_hash(manifest),
                               "implementation": "ELLMW-inspired, not author-released weights"},
            }, output)
    output.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ELLMW-style CRNN with writer-disjoint labels.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/ellmw_best.pt")
    parser.add_argument("--epochs", type=int)
    train(**vars(parser.parse_args()))
