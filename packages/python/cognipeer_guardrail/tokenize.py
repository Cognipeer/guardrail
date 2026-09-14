"""Character vocabulary encode/decode -- torch-free mirror of
``guardrail.char_cnn.CharVocab`` from the training repo, kept in exact
lock-step (same PAD/UNK ids, same left-truncate + right-pad rule) since the
ONNX graph was traced against that encoding."""

from __future__ import annotations

import json
from typing import Dict, List

PAD, UNK = 0, 1


class CharVocab:
    def __init__(self, stoi: Dict[str, int]):
        self.stoi = stoi

    @classmethod
    def load(cls, path: str) -> "CharVocab":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["stoi"])

    def encode(self, text: str, max_len: int) -> List[int]:
        ids = [self.stoi.get(c, UNK) for c in text[:max_len]]
        if len(ids) < max_len:
            ids += [PAD] * (max_len - len(ids))
        return ids
