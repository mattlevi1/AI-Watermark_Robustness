"""All experiment settings. A run directory stores the config it was created with."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMES = ("greenlist", "synthid")
CONDITIONS = ("none",) + SCHEMES  # "none" = unwatermarked model output


@dataclass
class Config:
    # Models
    model: str = "facebook/opt-1.3b"
    en_fr_model: str = "Helsinki-NLP/opus-mt-en-fr"
    fr_en_model: str = "Helsinki-NLP/opus-mt-fr-en"

    # Data
    n_calib: int = 200
    n_test: int = 800
    prompt_tokens: int = 100
    gen_tokens: int = 200
    human_tokens: int = 400  # stored now so the later length experiment keeps the same split
    seed: int = 0

    # Green-list watermark (Kirchenbauer et al., 2023)
    gamma: float = 0.25
    delta: float = 2.0
    hash_key: int = 15485863

    # SynthID-Text (Dathathri et al., 2024): one key per tournament layer
    ngram_len: int = 5
    synthid_keys: list = field(default_factory=lambda: [
        654, 400, 836, 123, 340, 443, 597, 160, 57, 29,
        590, 639, 13, 715, 468, 990, 966, 226, 324, 585,
        118, 504, 421, 521, 129, 669, 732, 225, 90, 960,
    ])
    sampling_table_size: int = 2 ** 16
    sampling_table_seed: int = 0
    context_history_size: int = 1024

    # Attacks and evaluation
    synonym_rates: list = field(default_factory=lambda: [0.10, 0.25, 0.50])
    target_fpr: float = 0.01

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))
