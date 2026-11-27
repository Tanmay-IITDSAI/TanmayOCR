from __future__ import annotations

import math
from pathlib import Path

import torch
from PIL import Image
from torch import nn

from common import Settings, Word, resolve_path
from ellmw_preprocess import prepare_word, segment_word_images

ARCHITECTURE = "ellmw-inspired-crnn-ctc-v1"


class ELLMWCRNN(nn.Module):
    """Reproducible interpretation of the underspecified paper, not author weights."""

    def __init__(self, classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2, 1)),
            nn.Conv2d(512, 512, (2, 1)), nn.ReLU(),
        )
        self.lstm = nn.LSTM(512, 256, bidirectional=True)
        self.classifier = nn.Linear(512, classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.cnn(images).squeeze(2).permute(2, 0, 1)
        sequence, _ = self.lstm(features)
        return self.classifier(sequence).log_softmax(2)


def is_symbol_only(text: str) -> bool:
    return not any(character.isalnum() for character in text)


def decode_ctc(log_probs: torch.Tensor, alphabet: str) -> list[tuple[str, float]]:
    scores, indices = log_probs.detach().cpu().max(2)
    decoded = []
    for batch in range(indices.shape[1]):
        previous, chars, confidences = 0, [], []
        for index, score in zip(indices[:, batch].tolist(), scores[:, batch].tolist()):
            if index != 0 and index != previous:
                chars.append(alphabet[index - 1])
                confidences.append(score)
            previous = index
        confidence = math.exp(sum(confidences) / len(confidences)) if confidences else 0.0
        decoded.append(("".join(chars), min(1.0, confidence)))
    return decoded


def load_checkpoint(path: Path, device: str) -> tuple[ELLMWCRNN, dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"No trained ELLMW checkpoint at {path}. Run prepare-labels, manually "
            "transcribe word crops, then train.py. Random weights are never used for OCR."
        )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Checkpoint architecture does not match this ELLMW implementation.")
    if not checkpoint.get("train_writers") or not checkpoint.get("validation_writers"):
        raise ValueError("Checkpoint must record writer-disjoint training and validation provenance.")
    alphabet = checkpoint["alphabet"]
    if not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("Checkpoint alphabet must contain unique characters.")
    model = ELLMWCRNN(len(alphabet) + 1)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


class ELLMWRecognizer:
    def __init__(self, cfg: Settings, checkpoint: str | Path | None = None):
        self.cfg = cfg
        self.model, self.metadata = load_checkpoint(
            resolve_path(checkpoint or cfg.ellmw["checkpoint"]), cfg.ellmw["device"]
        )
        if self.metadata.get("preprocess") != cfg.preprocess:
            raise ValueError("Inference preprocessing must match checkpoint training preprocessing.")

    @torch.inference_mode()
    def recognize(self, image: Image.Image, offset: tuple[int, int] = (0, 0)) -> list[dict]:
        crops = segment_word_images(image, self.cfg.preprocess)
        output = []
        batch_size = self.cfg.ellmw["batch_size"]
        for start in range(0, len(crops), batch_size):
            items = crops[start:start + batch_size]
            tensors = torch.stack([
                torch.from_numpy(prepare_word(crop, self.cfg.preprocess)) for _, _, crop in items
            ]).to(self.cfg.ellmw["device"])
            predictions = decode_ctc(self.model(tensors), self.metadata["alphabet"])
            for (line, box, _), (text, confidence) in zip(items, predictions):
                # Symbol-only reads are almost always specks / ruling remnants / filler dashes.
                if self.cfg.ellmw.get("drop_symbol_only_segments", False) and is_symbol_only(text):
                    continue
                absolute = tuple(value + offset[index % 2] for index, value in enumerate(box))
                word = Word(text=text, confidence=confidence, bounding_box=absolute)
                output.append({**word.model_dump(), "line": line})
        return output
