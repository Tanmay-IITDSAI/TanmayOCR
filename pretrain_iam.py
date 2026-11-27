"""Pretrain the ELLMW CNN-LSTM word recognizer on the public IAM handwritten words set.

The ELLMW authors did not release weights or their HEAS dataset, so this produces a
transparent public-data checkpoint. It uses the exact inference preprocessing
(``prepare_word``) so training and inference inputs match.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from common import ROOT, load_config, resolve_path
from ellmw_htr import ARCHITECTURE, ELLMWCRNN, decode_ctc
from ellmw_llm import edit_distance
from ellmw_preprocess import prepare_word

DATASET = "priyank-m/IAM_words_text_recognition"
FILES = {
    "train": "train-00000-of-00001-bfc7b63751c36ab0.parquet",
    "val": "val-00000-of-00001-472467affea948eb.parquet",
}
CACHE = Path.home() / ".cache" / "ehar_iam"
MAX_CTC_STEPS = 32


def download(split: str) -> Path:
    target = CACHE / f"{split}.parquet"
    if not target.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/main/data/{FILES[split]}"
        temporary = target.with_suffix(".part")
        urllib.request.urlretrieve(url, temporary)
        temporary.rename(target)
    return target


def _prepare(args: tuple[bytes, dict]) -> np.ndarray | None:
    data, config = args
    try:
        with Image.open(io.BytesIO(data)) as image:
            array = prepare_word(image.convert("L"), config)
    except (ValueError, OSError):
        return None
    return np.round((array[0] + 1) * 127.5).astype(np.uint8)


def ctc_steps(text: str) -> int:
    return len(text) + sum(left == right for left, right in zip(text, text[1:]))


def load_split(split: str, config: dict, limit: int | None, workers: int) -> tuple[np.ndarray, list[str]]:
    key = json.dumps(config, sort_keys=True)
    cache = CACHE / f"{split}_{hashlib.sha256(key.encode()).hexdigest()[:12]}_{limit}.npz"
    if cache.is_file():
        stored = np.load(cache, allow_pickle=False)
        if str(stored["config"]) == key:
            return stored["images"], stored["texts"].tolist()
    import pyarrow.parquet as pq
    rows = pq.read_table(download(split)).to_pylist()
    rows = [row for row in rows if row["text"] and row["text"].strip()
            and " " not in row["text"] and ctc_steps(row["text"]) <= MAX_CTC_STEPS]
    if limit:
        rows = random.Random(0).sample(rows, min(limit, len(rows)))
    with ProcessPoolExecutor(workers) as pool:
        arrays = list(pool.map(_prepare, [(row["image"]["bytes"], config) for row in rows],
                               chunksize=256))
    keep = [index for index, array in enumerate(arrays) if array is not None]
    images = np.stack([arrays[index] for index in keep])
    texts = [rows[index]["text"] for index in keep]
    np.savez(cache, images=images, texts=np.array(texts), config=np.array(key))
    return images, texts


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Light geometric + stroke-width jitter to narrow the IAM -> scanned-script gap."""
    size = batch.size(0)
    angle = torch.empty(size, device=batch.device).uniform_(-0.06, 0.06)
    shear = torch.empty(size, device=batch.device).uniform_(-0.3, 0.3)
    scale = torch.empty(size, device=batch.device).uniform_(0.85, 1.1)
    theta = torch.zeros(size, 2, 3, device=batch.device)
    theta[:, 0, 0] = scale * torch.cos(angle)
    theta[:, 0, 1] = -torch.sin(angle) + shear
    theta[:, 1, 0] = torch.sin(angle)
    theta[:, 1, 1] = scale * torch.cos(angle)
    grid = F.affine_grid(theta, batch.shape, align_corners=False)
    ink = (1 - batch) / 2
    ink = F.grid_sample(ink, grid, align_corners=False, padding_mode="zeros")
    thick = torch.rand(size, device=batch.device) < 0.3
    thin = torch.rand(size, device=batch.device) < 0.2
    dilated = F.max_pool2d(ink, 3, 1, 1)
    eroded = -F.max_pool2d(-ink, (1, 3), 1, (0, 1))
    ink = torch.where(thick[:, None, None, None], dilated, ink)
    ink = torch.where(thin[:, None, None, None], eroded, ink)
    return 1 - 2 * ink.clamp(0, 1)


def evaluate(model: nn.Module, images: torch.Tensor, texts: list[str], alphabet: str,
             device: str, batch_size: int = 512) -> dict:
    model.eval()
    errors = characters = word_errors = 0
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = images[start:start + batch_size].to(device).float() / 127.5 - 1
            for text, (hypothesis, _) in zip(texts[start:start + batch_size],
                                             decode_ctc(model(batch), alphabet)):
                errors += edit_distance(text, hypothesis)
                characters += len(text)
                word_errors += int(text != hypothesis)
    return {"cer": errors / characters, "word_accuracy": 1 - word_errors / len(texts)}


def pretrain(config: Path, output: Path, epochs: int, batch_size: int, learning_rate: float,
             limit: int | None, workers: int, overwrite: bool) -> Path:
    cfg = load_config(config)
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite checkpoint: {output} (use --overwrite).")
    device = cfg.ellmw["device"] if torch.cuda.is_available() else "cpu"
    seed = cfg.training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_images, train_texts = load_split("train", cfg.preprocess, limit, workers)
    val_images, val_texts = load_split("val", cfg.preprocess, limit and max(1, limit // 3), workers)
    alphabet = "".join(sorted({character for text in train_texts for character in text}))
    encoding = {character: index + 1 for index, character in enumerate(alphabet)}
    keep = [index for index, text in enumerate(val_texts) if set(text) <= set(alphabet)]
    val_images, val_texts = val_images[keep], [val_texts[index] for index in keep]
    print(json.dumps({"train_words": len(train_texts), "validation_words": len(val_texts),
                      "alphabet_size": len(alphabet), "device": device}), flush=True)
    train_tensor = torch.from_numpy(train_images)[:, None]
    val_tensor = torch.from_numpy(val_images)[:, None]
    labels = [torch.tensor([encoding[c] for c in text], dtype=torch.long) for text in train_texts]

    model = ELLMWCRNN(len(alphabet) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    steps = epochs * ((len(train_texts) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=steps)
    loss_function = nn.CTCLoss(blank=0, zero_infinity=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    best, history = float("inf"), []
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train_texts), generator=generator)
        losses = []
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch = train_tensor[index].to(device).float() / 127.5 - 1
            batch = augment(batch)
            targets = [labels[i] for i in index.tolist()]
            predictions = model(batch)
            loss = loss_function(
                predictions, torch.cat(targets).to(device),
                torch.full((len(targets),), predictions.size(0), dtype=torch.long),
                torch.tensor([len(t) for t in targets], dtype=torch.long),
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, val_tensor, val_texts, alphabet, device)
        record = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                  "validation_cer": metrics["cer"],
                  "validation_word_accuracy": metrics["word_accuracy"]}
        history.append(record)
        print(json.dumps(record), flush=True)
        if metrics["cer"] < best:
            best = metrics["cer"]
            torch.save({
                "architecture": ARCHITECTURE, "alphabet": alphabet,
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "train_writers": ["IAM-public-train-split"],
                "validation_writers": ["IAM-public-validation-split"],
                "validation_cer": metrics["cer"],
                "validation_word_accuracy": metrics["word_accuracy"],
                "preprocess": cfg.preprocess, "epoch": epoch + 1,
                "provenance": {
                    "dataset": DATASET,
                    "implementation": "ELLMW-inspired CNN-LSTM pretrained on public IAM words; "
                                      "not author-released weights",
                },
            }, output)
    output.with_suffix(".history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--limit", type=int, help="Subsample words (quick smoke runs).")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        args.output = resolve_path(load_config(args.config).ellmw["checkpoint"])
    print(pretrain(**vars(args)))
