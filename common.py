from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeAlias

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

BBox: TypeAlias = tuple[int, int, int, int]
ROOT = Path(__file__).resolve().parent


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    render: dict
    router: dict
    preprocess: dict
    chandra: dict
    ellmw: dict
    llm: dict
    confidence: dict
    evaluation: dict
    training: dict
    adaptation: dict

    @model_validator(mode="after")
    def validate_values(self) -> Settings:
        if self.render["dpi"] < 300:
            raise ValueError("Handwriting rendering requires at least 300 DPI.")
        for key in ("review_threshold", "fallback_threshold"):
            if not 0 <= self.confidence[key] <= 1:
                raise ValueError(f"{key} must be in [0, 1].")
        block = self.preprocess["adaptive_block_size"]
        if block < 3 or block % 2 == 0:
            raise ValueError("adaptive_block_size must be odd and >= 3.")
        if (self.ellmw["input_height"], self.ellmw["input_width"]) != (32, 128):
            raise ValueError("This ELLMW-style architecture uses 32x128 word crops.")
        if self.chandra["method"] != "hf":
            raise ValueError("Only local hf inference is enabled; PDFs must stay local.")
        return self


def load_config(path: str | Path = ROOT / "config.yaml") -> Settings:
    with Path(path).open(encoding="utf-8") as handle:
        return Settings.model_validate(yaml.safe_load(handle))


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Region(BaseModel):
    bbox: BBox
    label: str
    text: str = ""
    handwriting_verified: bool = False


class Word(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    bounding_box: BBox
    needs_review: bool = True
