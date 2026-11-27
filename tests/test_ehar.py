import json

import pytest
import torch
from PIL import Image, ImageDraw

from chandra_wrapper import pixel_bbox, regions_from_chunks
from common import load_config
from ellmw_htr import ELLMWCRNN, decode_ctc, load_checkpoint
from ellmw_llm import accept_correction
from ellmw_preprocess import segment_words
from evaluate import evaluate, expected_calibration_error, segment_counts, text_counts
from reconstructor import reconstruct
from renderer import parse_pages, render_pdf
from train import validate_writer_splits


def test_ctc_model_shape_and_backward():
    torch.set_num_threads(2)
    model = ELLMWCRNN(4)
    output = model(torch.ones(2, 1, 32, 128))
    assert tuple(output.shape) == (32, 2, 4)
    loss = torch.nn.CTCLoss()(
        output, torch.tensor([1, 2, 2, 3]),
        torch.tensor([32, 32]), torch.tensor([2, 2]),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert model.classifier.weight.grad is not None


def test_ctc_repeated_characters_require_blank():
    logits = torch.full((5, 1, 3), -20.0)
    for step, index in enumerate([1, 1, 0, 1, 2]):
        logits[step, 0, index] = 0
    decoded, = decode_ctc(logits.log_softmax(2), "ab")
    assert decoded[0] == "aab"
    assert decoded[1] > 0.99


def test_missing_checkpoint_never_transcribes_random_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="Random weights are never used"):
        load_checkpoint(tmp_path / "missing.pt", "cpu")


def test_bbox_scaling_and_deleted_content():
    config = load_config().chandra
    regions = regions_from_chunks([
        {"label": "Text", "bbox": [100, 100, 900, 200],
         "content": "<p>kept <del>deleted</del> words</p>"},
        {"label": "Crossed-Out", "bbox": [0, 0, 50, 50], "content": "exclude"},
        {"label": "Figure", "bbox": [0, 0, 50, 50], "content": "exclude"},
    ], (1000, 1000), (2000, 3000), config)
    assert len(regions) == 1
    assert regions[0].bbox == (200, 300, 1800, 600)
    assert regions[0].text == "kept words"
    assert regions[0].handwriting_verified is False
    with pytest.raises(ValueError, match="Empty/inverted"):
        pixel_bbox([4, 4, 2, 2], (10, 10), (100, 100))


def test_writer_leakage_and_single_writer_rejected():
    with pytest.raises(ValueError, match="Writer leakage"):
        validate_writer_splits([
            {"student_id": "w1", "split": "train"},
            {"student_id": "w1", "split": "test"},
        ])
    with pytest.raises(ValueError, match="two distinct writers"):
        validate_writer_splits([{"student_id": "w1", "split": "train"}])


def test_word_error_counts_include_insertions():
    result = text_counts("a b", "a b c d e")
    assert result["word_edits"] == 3
    assert result["reference_words"] == 2
    assert result["bow_missed_words"] == 0


def test_evaluation_hard_threshold_and_provenance():
    cfg = load_config().evaluation
    reference = [{"id": "p1", "student_id": "held-out", "verified": True, "split": "test",
                  "text": "a b c d e", "segments": None, "complex_layout": True}]
    prediction = [{"id": "p1", "student_id": "held-out", "text": "a b c d x",
                   "route": "C", "seconds": 2, "engine": "ellmw",
                   "train_writers": ["train"], "validation_writers": ["val"]}]
    report, _ = evaluate(reference, prediction, cfg)
    assert report["word_accuracy_1_minus_wer"] == 0.8
    assert report["unseen_writer_ellmw_target_met"] is True
    assert report["misrouting_rate"] == 1
    assert report["segmentation_f1"] is None
    assert report["ece_raw_words"] is None
    prediction[0]["text"] = "a b c x y"
    report, _ = evaluate(reference, prediction, cfg)
    assert report["unseen_writer_ellmw_target_met"] is False
    prediction[0]["train_writers"] = ["held-out"]
    with pytest.raises(ValueError, match="Writer leakage"):
        evaluate(reference, prediction, cfg)
    reference[0]["verified"] = False
    with pytest.raises(ValueError, match="manually verified"):
        evaluate(reference, prediction, cfg)


def test_ece_endpoints_and_segmentation_wrong_question():
    assert expected_calibration_error([
        {"confidence": 1.0, "correct": 1}, {"confidence": 0.0, "correct": 0}
    ]) == 0
    assert expected_calibration_error([{"confidence": 0.8, "correct": 0}]) == 0.8
    ref = [{"page": 1, "question_number": "1", "bounding_box": [0, 0, 100, 100]}]
    pred = [{**ref[0], "question_number": "2"}]
    assert segment_counts(ref, pred, 0.5)["true_positive"] == 0
    assert segment_counts(ref, ref, 0.5)["true_positive"] == 1


def test_correction_rejects_worse_plausibility_or_hallucination():
    assert accept_correction("a b c d", "a b c e", -1, -2, 0.25)[0] is False
    assert accept_correction("a b", "a b c d e", -2, -1, 0.25)[0] is False
    assert accept_correction("a b c d", "a b c e", -2, -1, 0.25)[0] is True
    assert accept_correction("same", "same", -2, -2, 0.25) == (False, "unchanged")


def test_render_dpi_and_page_selection(tmp_path):
    import pymupdf
    source = tmp_path / "synthetic.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=72, height=144)
        page.insert_text((5, 30), "test")
        document.save(source)
    pages = list(render_pdf(source))
    assert pages[0][0] == 1
    assert pages[0][1].size == (300, 600)
    assert parse_pages("1-2,2,4", 4) == [1, 2, 4]
    with pytest.raises(ValueError):
        parse_pages("0", 4)


def test_word_crops_stay_in_original_coordinate_frame():
    image = Image.new("RGB", (250, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 40, 35), fill="black")
    draw.rectangle((90, 20, 120, 35), fill="black")
    draw.rectangle((20, 65, 50, 80), fill="black")
    words = segment_words(image, load_config().preprocess)
    assert len(words) == 3
    assert [line for line, _ in words] == [0, 0, 1]
    assert all(0 <= box[0] < box[2] <= 250 and 0 <= box[1] < box[3] <= 100
               for _, box in words)


def test_ruled_paper_does_not_merge_all_words():
    image = Image.new("RGB", (500, 140), "white")
    draw = ImageDraw.Draw(image)
    for y in [55, 110]:
        draw.line((0, y, 499, y - 2), fill="black", width=2)
        draw.rectangle((30, y - 25, 70, y - 5), fill="black")
        draw.rectangle((160, y - 25, 200, y - 5), fill="black")
    words = segment_words(image, load_config().preprocess)
    assert len(words) == 4
    assert [line for line, _ in words] == [0, 0, 1, 1]


def test_reconstruction_continuations_and_numbered_answers():
    blocks = [
        {"raw_text": "unmarked introduction"},
        {"raw_text": "1. first answer"}, {"raw_text": "continued on next page"},
        {"raw_text": "Q2 second answer"},
    ]
    questions = reconstruct("writer", "script", blocks)["questions"]
    assert [question["question_number"] for question in questions] == [None, "1", "2"]
    assert len(questions[1]["answer_blocks"]) == 2


def test_training_checkpoint_roundtrip(tmp_path):
    import yaml
    from train import train
    from ellmw_htr import ELLMWRecognizer
    cfg = load_config()
    cfg.ellmw["device"] = "cpu"
    cfg.training["batch_size"] = 2
    checkpoint = tmp_path / "trained.pt"
    cfg.ellmw["checkpoint"] = str(checkpoint)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg.model_dump()))
    image = Image.new("RGB", (100, 40), "white")
    ImageDraw.Draw(image).text((10, 10), "ab", fill="black")
    image_path = tmp_path / "word.png"
    image.save(image_path)
    rows = [
        {"id": writer, "student_id": writer, "split": split, "image": str(image_path),
         "text": "ab", "verified": True, "handwriting_verified": True}
        for writer, split in [("synthetic-train", "train"), ("synthetic-val", "validation")]
    ]
    manifest = tmp_path / "labels.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    train(manifest, config_path, checkpoint, epochs=1)
    engine = ELLMWRecognizer(cfg)
    assert engine.metadata["train_writers"] == ["synthetic-train"]
    assert engine.metadata["validation_writers"] == ["synthetic-val"]
    # This proves train/save/load/infer wiring only, NOT handwriting accuracy.
    assert isinstance(engine.recognize(image), list)


def test_low_confidence_route_c_retries_and_records_both_attempts(tmp_path, monkeypatch):
    import main
    import yaml
    from common import Region
    cfg = load_config()
    cfg.ellmw["device"] = "cpu"
    cfg.llm["enabled"] = False
    checkpoint = tmp_path / "stub.pt"
    checkpoint.write_bytes(b"test provenance, not a model")
    cfg.ellmw["checkpoint"] = str(checkpoint)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump()))
    source = tmp_path / "source.pdf"
    source.write_bytes(b"mocked renderer input")
    image = Image.new("RGB", (200, 80), "white")

    class FakeRecognizer:
        def __init__(self, *_):
            self.metadata = {"train_writers": ["train"], "validation_writers": ["val"]}

        def recognize(self, crop, offset):
            return [{"text": "word", "confidence": 0.2, "line": 0,
                     "bounding_box": [offset[0], offset[1], offset[0] + 10, offset[1] + 10]}]

    class FakeChandra:
        def __init__(self, _):
            pass

        def parse(self, image, directory):
            return [Region(bbox=(10, 10, 100, 50), label="handwriting",
                           handwriting_verified=True, text="word")], "word"

        def close(self):
            pass

    monkeypatch.setattr(main, "ELLMWRecognizer", FakeRecognizer)
    monkeypatch.setattr(main, "Chandra", FakeChandra)
    monkeypatch.setattr(main, "render_pdf", lambda *args: iter([(1, image)]))
    monkeypatch.setattr(main, "inspect_page", lambda *args: {"route": "C", "native_text_chars": 0})
    result = main.run(source, mode="hybrid", output=tmp_path / "output", config=config)
    report = json.loads((result / "run.json").read_text())
    assert report["pages"][0]["fallback_triggered"] is True
    assert report["pages"][0]["final_route"] == "D"
    attempts = json.loads((result / "page_0001/attempts.json").read_text())
    assert attempts[0]["route"] == "C"
    final = json.loads((result / "transcription.json").read_text())
    block = final["questions"][0]["answer_blocks"][0]
    assert block["chandra_text"] == "word"
    assert block["needs_review"] is True
    from common import file_hash
    region_file = tmp_path / "regions.json"
    region_file.write_text(json.dumps({
        "source_sha256": file_hash(source), "dpi": 300, "verified": True,
        "pages": {"1": [{"bbox": [20, 20, 80, 40], "label": "handwriting", "text": "word",
                         "handwriting_verified": True, "include": True}]},
    }))
    reviewed = main.run(source, mode="hybrid", output=tmp_path / "reviewed",
                        config=config, regions_file=region_file)
    structured = json.loads((reviewed / "transcription.json").read_text())
    assert structured["questions"][0]["answer_blocks"][0]["bounding_box"] == [20, 20, 80, 40]
    invalid = json.loads(region_file.read_text())
    invalid["source_sha256"] = "wrong-pdf"
    region_file.write_text(json.dumps(invalid))
    with pytest.raises(ValueError, match="match this PDF hash and DPI"):
        main.run(source, mode="hybrid", output=tmp_path / "invalid",
                 config=config, regions_file=region_file)


def test_curved_ruling_is_removed_without_merging_words():
    image = Image.new("RGB", (600, 120), "white")
    draw = ImageDraw.Draw(image)
    draw.line([(x, 80 + 12 * ((x - 300) / 300) ** 2) for x in range(0, 600, 5)], fill="black", width=3)
    for x in (40, 230, 420):
        draw.rectangle((x, 45, x + 60, 70), fill="black")
    words = segment_words(image, load_config().preprocess)
    assert len(words) == 3
    assert all(box[3] - box[1] < 45 for _, box in words)


def test_chandra_alignment_skips_noise_crops_and_missing_tokens():
    from adapt import align
    from ellmw_htr import is_symbol_only
    pairs = align(["Tne", "..", "quick", "brwn"], [30, 10, 50, 50],
                  ["The", "quick", "brown", "fox"], gap=0.5)
    assert [(i, j) for i, j, _ in pairs] == [(0, 0), (2, 1), (3, 2)]
    assert is_symbol_only("..") and is_symbol_only('" -') and not is_symbol_only("B.R.")


def test_transcript_html_is_sanitised_and_lists_are_not_renumbered():
    from transcribe import chunk_text, sanitise
    fragment = ('<ol><li>The Act <del>1929</del> was passed</li><li>• girls <sup>at</sup> 16</li></ol>'
                '<p onclick="x()">ok<script>alert(1)</script><img src=x onerror=y></p>')
    cleaned = sanitise(fragment)
    assert "<script" not in cleaned and "onclick" not in cleaned and "<img" not in cleaned
    assert "<ol" not in cleaned and "<li" not in cleaned and "2." not in cleaned
    assert chunk_text(fragment).splitlines() == ["The Act ~~1929~~ was passed", "• girls at 16", "ok"]
    assert chunk_text(fragment, keep_deleted=False).splitlines()[0] == "The Act was passed"


def test_zip_inputs_are_flattened_deduplicated_and_filtered(tmp_path):
    import zipfile
    from transcribe import collect_pdfs
    archive = tmp_path / "batch.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../../evil/a.pdf", b"%PDF-1.4")
        handle.writestr("class/a.pdf", b"%PDF-1.4")
        handle.writestr("__MACOSX/class/._a.pdf", b"junk")
        handle.writestr("notes.txt", b"hi")
    found = collect_pdfs(archive, tmp_path / "inputs")
    assert sorted(path.name for path in found) == ["a.pdf", "a_2.pdf"]
    assert all(path.parent == tmp_path / "inputs" for path in found)
    assert not (tmp_path / "evil").exists()
