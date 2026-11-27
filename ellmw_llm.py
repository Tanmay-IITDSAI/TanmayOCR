from __future__ import annotations

import gc

import torch

SYSTEM_PROMPT = (
    "You are an OCR post-correction engine. Below is raw text extracted from "
    "a student's handwritten exam script. Fix spelling, grammar, and formatting "
    "errors (e.g., 'their' to 'there', 'did not allowed' to 'did not allow'). "
    "Do not change the meaning. Output only the corrected text."
)


def edit_distance(reference: list | str, hypothesis: list | str) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, expected in enumerate(reference, 1):
        updated = [i]
        for j, actual in enumerate(hypothesis, 1):
            updated.append(min(updated[-1] + 1, row[j] + 1,
                               row[j - 1] + (expected != actual)))
        row = updated
    return row[-1]


def accept_correction(raw: str, candidate: str, raw_score: float,
                      candidate_score: float, max_edits: float) -> tuple[bool, str]:
    if not candidate.strip():
        return False, "empty_correction"
    if candidate.strip() == raw.strip():
        return False, "unchanged"
    if edit_distance(raw.split(), candidate.split()) / max(1, len(raw.split())) > max_edits:
        return False, "excessive_word_changes"
    if candidate_score < raw_score:
        return False, "language_model_plausibility_decreased"
    return True, "accepted_not_semantically_guaranteed"


class LocalCorrector:
    def __init__(self, config: dict, device: str):
        self.config, self.device = config, device
        self.model = self.tokenizer = None

    def _load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config["model"], local_files_only=self.config["local_files_only"]
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config["model"], local_files_only=self.config["local_files_only"],
                dtype=torch.bfloat16 if self.device.startswith("cuda") else torch.float32,
            ).to(self.device).eval()

    @torch.inference_mode()
    def _score(self, text: str) -> float:
        tokens = self.tokenizer(text, return_tensors="pt").to(self.device)
        if tokens.input_ids.shape[1] < 2:
            return float("-inf")
        return -float(self.model(**tokens, labels=tokens.input_ids).loss)

    @torch.inference_mode()
    def correct(self, text: str) -> dict:
        if not self.config["enabled"]:
            return {"text": text, "candidate": None, "accepted": False, "reason": "disabled"}
        if not text.strip():
            return {"text": text, "candidate": None, "accepted": False, "reason": "empty_raw_text"}
        self._load()
        inputs = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": text}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        generated = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=self.config["max_new_tokens"],
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_ids = generated[0, inputs.input_ids.shape[1]:]
        candidate = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        raw_score, candidate_score = self._score(text), self._score(candidate)
        if len(new_ids) >= self.config["max_new_tokens"]:
            accepted, reason = False, "correction_token_limit"
        else:
            accepted, reason = accept_correction(
                text, candidate, raw_score, candidate_score, self.config["max_edit_fraction"]
            )
        return {
            "text": candidate if accepted else text, "candidate": candidate,
            "accepted": accepted, "reason": reason,
            "raw_lm_score": raw_score, "candidate_lm_score": candidate_score,
        }

    def close(self) -> None:
        self.model = self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
