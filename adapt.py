"""Chandra-supervised ELLMW writer adaptation (the ELLMW + Chandra algorithm).

1. Chandra (layout + text) gives each region's word sequence.
2. ELLMW segmentation gives the region's word crops in reading order.
3. An order-preserving alignment (DP) pairs crops with Chandra words, scoring each pair by
   the current ELLMW hypothesis (character edit distance) and by width-per-character
   consistency. Confident pairs become pseudo-labels.
4. The IAM-pretrained ELLMW CNN-LSTM is fine-tuned on the pseudo-labels (mixed with IAM
   words to avoid forgetting); the alignment is then repeated with the adapted model.

Evaluation is leave-one-page-out: Chandra text of the scored page is never used to train
the model that reads it. Agreement with Chandra is reported, which is NOT accuracy against
human references.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from common import ROOT, file_hash, load_config, resolve_path, write_json
from ellmw_htr import ARCHITECTURE, ELLMWCRNN, decode_ctc, is_symbol_only, load_checkpoint
from ellmw_llm import edit_distance
from ellmw_preprocess import prepare_word, segment_word_images
from evaluate import aggregate, text_counts
from pretrain_iam import MAX_CTC_STEPS, augment, ctc_steps, load_split

MARKERS = re.compile(r"^[•·\-–—*]+$")


def chandra_tokens(text: str) -> list[str]:
    return [token for token in text.split() if not MARKERS.match(token)]


def normalise(text: str) -> str:
    return re.sub(r"[^0-9a-z]", "", text.lower())


def load_regions(run_dir: Path, cfg) -> list[dict]:
    """Regions (with Chandra text) and their ELLMW word crops from a saved run."""
    regions = []
    for page_dir in sorted(run_dir.glob("page_*")):
        page = int(page_dir.name.split("_")[1])
        with Image.open(page_dir / "render.png") as rendered:
            image = rendered.convert("RGB")
        for index, region in enumerate(json.loads((page_dir / "regions.json").read_text())):
            crop = image.crop(tuple(region["bbox"]))
            words = segment_word_images(crop, cfg.preprocess)
            regions.append({
                "page": page, "region": index, "bbox": region["bbox"], "label": region["label"],
                "chandra": region.get("text") or "", "tokens": chandra_tokens(region.get("text") or ""),
                "boxes": [box for _, box, _ in words], "lines": [line for line, _, _ in words],
                "arrays": np.stack([np.round((prepare_word(word, cfg.preprocess)[0] + 1) * 127.5)
                                    .astype(np.uint8) for _, _, word in words])
                if words else np.zeros((0, 32, 128), np.uint8),
                "crops": [word for _, _, word in words],
            })
    return regions


@torch.inference_mode()
def read(model: nn.Module, arrays: np.ndarray, alphabet: str, device: str) -> list[tuple[str, float]]:
    if len(arrays) == 0:
        return []
    model.eval()
    output = []
    for start in range(0, len(arrays), 256):
        batch = torch.from_numpy(arrays[start:start + 256])[:, None].to(device).float() / 127.5 - 1
        output.extend(decode_ctc(model(batch), alphabet))
    return output


def align(hypotheses: list[str], widths: list[int], tokens: list[str],
          gap: float) -> list[tuple[int, int, float]]:
    """Order-preserving alignment of word crops to Chandra tokens."""
    n, m = len(hypotheses), len(tokens)
    if not n or not m:
        return []
    total_chars = sum(len(token) for token in tokens)
    px_per_char = sum(widths) / max(1, total_chars)

    def cost(i: int, j: int) -> float:
        reference, hypothesis = normalise(tokens[j]), normalise(hypotheses[i])
        cer = edit_distance(reference, hypothesis) / max(1, len(reference), len(hypothesis))
        ratio = widths[i] / max(1.0, px_per_char * len(tokens[j]))
        return 0.5 * cer + 0.5 * min(1.0, abs(math.log(max(ratio, 1e-3))) / math.log(2.5))

    score = np.zeros((n + 1, m + 1))
    score[:, 0] = np.arange(n + 1) * gap
    score[0, :] = np.arange(m + 1) * gap
    move = np.zeros((n + 1, m + 1), dtype=np.int8)
    costs = {}
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs[i - 1, j - 1] = cost(i - 1, j - 1)
            options = (score[i - 1, j - 1] + costs[i - 1, j - 1],
                       score[i - 1, j] + gap, score[i, j - 1] + gap)
            move[i, j] = int(np.argmin(options))
            score[i, j] = options[move[i, j]]
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if move[i, j] == 0:
            pairs.append((i - 1, j - 1, costs[i - 1, j - 1]))
            i, j = i - 1, j - 1
        elif move[i, j] == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def pseudo_labels(regions: list[dict], model: nn.Module, alphabet: str, device: str,
                  config: dict) -> list[dict]:
    rows = []
    for region in regions:
        if not region["tokens"] or not region["boxes"]:
            continue
        hypotheses = [text for text, _ in read(model, region["arrays"], alphabet, device)]
        widths = [box[2] - box[0] for box in region["boxes"]]
        for i, j, pair_cost in align(hypotheses, widths, region["tokens"], config["gap_cost"]):
            label = "".join(character for character in region["tokens"][j] if character in alphabet)
            if (pair_cost > config["max_pair_cost"] or not normalise(label)
                    or ctc_steps(label) > MAX_CTC_STEPS):
                continue
            rows.append({"page": region["page"], "region": region["region"], "word": i,
                         "text": label, "chandra_token": region["tokens"][j],
                         "ellmw_hypothesis": hypotheses[i], "cost": round(pair_cost, 4),
                         "array": region["arrays"][i], "crop": region["crops"][i]})
    return rows


def finetune(base: dict, rows: list[dict], iam: tuple[np.ndarray, list[str]], config: dict,
             device: str, seed: int) -> nn.Module:
    alphabet = base["alphabet"]
    encoding = {character: index + 1 for index, character in enumerate(alphabet)}
    model = ELLMWCRNN(len(alphabet) + 1)
    model.load_state_dict(base["state_dict"])
    model.to(device)
    if not rows:
        return model.eval()
    generator = random.Random(seed)
    torch.manual_seed(seed)
    iam_images, iam_texts = iam
    iam_pool = [i for i, text in enumerate(iam_texts) if set(text) <= set(alphabet)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=1e-4)
    loss_function = nn.CTCLoss(blank=0, zero_infinity=True)
    pseudo_images = np.stack([row["array"] for row in rows])
    pseudo_texts = [row["text"] for row in rows]
    for _ in range(config["steps"]):
        model.train()
        chosen = [generator.randrange(len(rows)) for _ in range(config["pseudo_per_batch"])]
        replay = generator.sample(iam_pool, config["iam_per_batch"])
        images = np.concatenate([pseudo_images[chosen], iam_images[replay]])
        texts = [pseudo_texts[i] for i in chosen] + [iam_texts[i] for i in replay]
        batch = augment(torch.from_numpy(images)[:, None].to(device).float() / 127.5 - 1)
        targets = [torch.tensor([encoding[c] for c in text]) for text in texts]
        predictions = model(batch)
        loss = loss_function(
            predictions, torch.cat(targets).to(device),
            torch.full((len(texts),), predictions.size(0), dtype=torch.long),
            torch.tensor([len(t) for t in targets], dtype=torch.long),
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    return model.eval()


def adapt(regions: list[dict], base: dict, iam, config: dict, device: str, seed: int):
    base_model = ELLMWCRNN(len(base["alphabet"]) + 1)
    base_model.load_state_dict(base["state_dict"])
    base_model.to(device).eval()
    model, rows = base_model, []
    for _ in range(config["rounds"]):
        rows = pseudo_labels(regions, model, base["alphabet"], device, config)
        model = finetune(base, rows, iam, config, device, seed)
    return model, rows


def region_text(region: dict, model: nn.Module, alphabet: str, device: str,
                drop_symbols: bool = True) -> str:
    texts = [text for text, _ in read(model, region["arrays"], alphabet, device)]
    lines: dict[int, list[str]] = {}
    for line, text in zip(region["lines"], texts):
        if not (drop_symbols and is_symbol_only(text)):
            lines.setdefault(line, []).append(text)
    return " ".join(" ".join(words) for words in lines.values())


def agreement(regions: list[dict], model: nn.Module, alphabet: str, device: str,
              drop_symbols: bool = True) -> dict:
    rows = [text_counts(" ".join(region["tokens"]),
                        region_text(region, model, alphabet, device, drop_symbols))
            for region in regions if region["tokens"]]
    return aggregate(rows)


def run(layout_run: Path, student_id: str, config_path: Path, base_checkpoint: Path | None,
        output: Path | None, skip_lopo: bool = False) -> dict:
    cfg = load_config(config_path)
    settings = cfg.adaptation
    drop_symbols = cfg.ellmw.get("drop_symbol_only_segments", False)
    device = cfg.ellmw["device"] if torch.cuda.is_available() else "cpu"
    base_path = resolve_path(base_checkpoint or cfg.ellmw["checkpoint"])
    _, base = load_checkpoint(base_path, "cpu")
    if base.get("preprocess") != cfg.preprocess:
        raise ValueError("Base checkpoint preprocessing differs from config; re-run pretrain_iam.py.")
    report_dir = layout_run / "adaptation"
    report_dir.mkdir(exist_ok=True)
    regions = load_regions(layout_run, cfg)
    iam = load_split("train", cfg.preprocess, None, 8)
    pages = sorted({region["page"] for region in regions})
    base_model = ELLMWCRNN(len(base["alphabet"]) + 1)
    base_model.load_state_dict(base["state_dict"])
    base_model.to(device).eval()
    report: dict = {
        "student_id": student_id, "layout_run": str(layout_run),
        "base_checkpoint": str(base_path), "base_checkpoint_sha256": file_hash(base_path),
        "settings": settings, "note": "Agreement with Chandra, NOT accuracy vs human references.",
        "leave_one_page_out": {},
    }
    if not skip_lopo and len(pages) > 1:
        for page in pages:
            training = [region for region in regions if region["page"] != page]
            held_out = [region for region in regions if region["page"] == page]
            model, rows = adapt(training, base, iam, settings, device, cfg.training["seed"])
            report["leave_one_page_out"][page] = {
                "pseudo_labels_from_other_pages": len(rows),
                "iam_only": agreement(held_out, base_model, base["alphabet"], device, drop_symbols),
                "chandra_adapted": agreement(held_out, model, base["alphabet"], device, drop_symbols),
            }
            print(json.dumps({"held_out_page": page, **{
                key: {name: round(value, 4) for name, value in metrics.items()
                      if name in ("wer", "cer")} if isinstance(metrics, dict) else metrics
                for key, metrics in report["leave_one_page_out"][page].items()}}), flush=True)
        totals = {}
        for key in ("iam_only", "chandra_adapted"):
            rows = [{name: report["leave_one_page_out"][page][key][name] for name in
                     ("word_edits", "reference_words", "character_edits",
                      "reference_characters", "bow_missed_words")} for page in pages]
            totals[key] = aggregate(rows)
        report["leave_one_page_out_overall"] = totals
    model, rows = adapt(regions, base, iam, settings, device, cfg.training["seed"])
    crops_dir = report_dir / "pseudo_label_crops"
    crops_dir.mkdir(exist_ok=True)
    manifest = []
    for row in rows:
        name = f"p{row['page']}_r{row['region']:03d}_w{row['word']:04d}.png"
        row["crop"].save(crops_dir / name)
        manifest.append({
            "id": f"{layout_run.parent.name}:p{row['page']}:r{row['region']}:w{row['word']}",
            "student_id": student_id, "split": "unassigned", "image": str(crops_dir / name),
            "text": row["text"], "verified": False, "handwriting_verified": False,
            "source": "chandra_pseudo_label", "chandra_token": row["chandra_token"],
            "ellmw_hypothesis": row["ellmw_hypothesis"], "alignment_cost": row["cost"],
        })
    (report_dir / "pseudo_labels.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in manifest), encoding="utf-8")
    output = output or ROOT / "checkpoints" / f"ellmw_adapted_{student_id}.pt"
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "architecture": ARCHITECTURE, "alphabet": base["alphabet"],
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "train_writers": base["train_writers"] + [student_id],
        "validation_writers": base["validation_writers"],
        "preprocess": cfg.preprocess,
        "provenance": {
            "implementation": "ELLMW-inspired CNN-LSTM: IAM pretraining + Chandra pseudo-label "
                              "writer adaptation; not author-released weights",
            "base_checkpoint_sha256": file_hash(base_path),
            "pseudo_labels": len(rows), "layout_run": str(layout_run),
        },
    }, output)
    report.update(adapted_checkpoint=str(output), pseudo_labels=len(rows),
                  pseudo_label_manifest=str(report_dir / "pseudo_labels.jsonl"))
    write_json(report_dir / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("layout_run", type=Path,
                        help="A main.py run directory (prepare-labels/hybrid) with Chandra regions.")
    parser.add_argument("--student-id", default="sample-writer-001")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--base-checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--skip-lopo", action="store_true", help="Skip leave-one-page-out evaluation.")
    args = parser.parse_args()
    result = run(args.layout_run, args.student_id, args.config, args.base_checkpoint,
                 args.output, args.skip_lopo)
    print(json.dumps({key: value for key, value in result.items() if key != "leave_one_page_out"},
                     indent=2))
