from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


CATEGORIES = ("Injury", "Treatment", "Cause", "Prognosis")
HEADS = ("injury", "treat", "cause", "prog")

LABEL_MAPS = {
    "injury": {"O": 0, "B-Injury": 1, "I-Injury": 2},
    "treat": {"O": 0, "B-Treatment": 1, "I-Treatment": 2},
    "cause": {"O": 0, "B-Cause": 1, "I-Cause": 2},
    "prog": {"O": 0, "B-Prognosis": 1, "I-Prognosis": 2},
}

ID2LABEL_MAPS = {
    head: {idx: label for label, idx in labels.items()}
    for head, labels in LABEL_MAPS.items()
}

CATEGORY_TO_HEAD = {
    "Injury": "injury",
    "Treatment": "treat",
    "Cause": "cause",
    "Prognosis": "prog",
}

HEAD_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_HEAD.items()}


@dataclass(frozen=True)
class BuildConfig:
    output_dir: Path
    summaries_file: Path
    taxonomy_file: Path
    treatment_file: Path
    cause_file: Path
    prognosis_file: Path
    spacy_general: str = "en_core_sci_md"
    spacy_biomed: str = "en_ner_bc5cdr_md"
    embedder: str = "sentence-transformers/all-mpnet-base-v2"
    tokenizer: str = "numind/NuNER-v2.0"
    sim_thresholds: dict[str, float] = field(default_factory=lambda: {
        "Injury": 0.80,
        "Treatment": 0.75,
        "Cause": 0.60,
        "Prognosis": 0.60,
    })
    margin_delta: float = 0.08
    spacy_batch: int = 64
    embed_batch: int = 256
    window_chars: int = 512
    window_stride: int = 128
    llm_model: str = "gpt-4o-mini"
    seed: int = 42


@dataclass(frozen=True)
class TrainConfig:
    dataset_path: Path
    output_dir: Path
    base_model: str = "numind/NuNER-v2.0"
    seed: int = 42
    epochs: int = 20
    learning_rate: float = 2e-5
    batch_train: int = 16
    batch_eval: int = 16
    max_len: int = 128
    o_drop_p: float = 0.30
    focal_alpha: float = 0.25
    focal_gamma: float = 1.5
