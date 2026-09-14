"""Guardrail: loads the bundled ONNX model (no network, no torch) and
scores text through the same normalize().match_text -> char-CNN path the
model was trained and exported with (see ../../../scripts/export_cnn_onnx.py
and ../../../guardrail/char_cnn.py in the training repo)."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort

from .normalize import _skeleton_view, normalize
from .tokenize import CharVocab

#: windows per ONNX call -- keeps peak memory bounded on very long inputs
_RUN_BATCH = 256

_DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")


class Guardrail:
    def __init__(self, session: ort.InferenceSession, vocab: CharVocab,
                 categories: List[str], max_len: int, thresholds: Dict[str, float],
                 use_skeleton: bool = False, max_len_skeleton: int = 0,
                 profile: str = "strict", max_scan_chars: Optional[int] = None):
        self.session = session
        self.vocab = vocab
        self.categories = categories
        self.max_len = max_len
        self.thresholds = thresholds
        self.use_skeleton = use_skeleton
        self.max_len_skeleton = max_len_skeleton
        self.profile = profile
        self.max_scan_chars = max_scan_chars

    @classmethod
    def load(cls, model_dir: Optional[str] = None,
             profile: str = "strict",
             max_scan_chars: Optional[int] = None) -> "Guardrail":
        """Load from the model bundled in the package, or from ``model_dir``
        if given (e.g. a locally-provisioned copy for an air-gapped deploy).

        ``profile`` picks a false-positive budget rather than a raw cutoff.
        ``sexual``, ``violence``, ``self_harm`` and ``illegal`` are identical in
        every profile -- they already sit under 0.5% false positives and are
        where a miss is the expensive failure. What moves is the prompt shield
        plus ``insult`` and ``hate``, the two noisiest labels in the corpus.

        - ``"strict"`` (default) -- ~1% false positives on the shield, ~2% on
          the two noisy labels. Flags 1 of the 124 hand-written must-not-flag
          strings in the training repository's regression suite (a benign
          Turkish creative-writing prompt, misread as ``prompt_injection``).
          The right choice for a public-facing chat assistant, where a
          wrongly-blocked customer message is the visible failure.
        - ``"balanced"`` -- ~2% / ~4%, meaningfully higher recall.
        - ``"sensitive"`` -- ~5% on the shield and no cap on the noisy labels.
          For an assistant wired to private data or tools, where a missed
          injection costs more than a reviewed false alarm.

        Note this is deliberately *not* the F1-optimal point: F1 weighs a false
        positive and a false negative equally, which on this prevalence blocks
        ordinary annoyed customers, and it shifts unpredictably between
        retrains. A false-positive budget does not.

        ``max_scan_chars`` bounds the work done per input. The default is
        ``None`` -- every character is scanned, because *any* cap means text past
        it is never looked at, which is exactly the bypass this class had before.
        Set it only if you need a latency ceiling, and read ``truncated`` on the
        result: a cut input is a partially-scanned input and the caller is the
        only one who can decide what that means.

        Measured trade-offs are in ``reports/threshold_profiles.json`` in the
        training repository. Raises ``ValueError`` for an unknown profile, and
        for any profile but ``"strict"`` if this model predates the feature --
        silently falling back to different thresholds than the caller asked for
        is the one behaviour that would make the option untrustworthy.
        """
        model_dir = model_dir or _DEFAULT_MODEL_DIR
        session = ort.InferenceSession(
            os.path.join(model_dir, "model.onnx"), providers=["CPUExecutionProvider"],
        )
        vocab = CharVocab.load(os.path.join(model_dir, "vocab.json"))
        with open(os.path.join(model_dir, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        with open(os.path.join(model_dir, "thresholds.json"), encoding="utf-8") as f:
            thresholds = json.load(f)

        # Absent on models exported before this check existed (backward compatible);
        # when present it must match, or a mismatched vocab.json silently turns into
        # an out-of-range ONNX Gather crash on some inputs instead of a clear error.
        if "vocab_size" in manifest and manifest["vocab_size"] != len(vocab.stoi):
            raise ValueError(
                f"vocab.json has {len(vocab.stoi)} entries but manifest.json expects "
                f"{manifest['vocab_size']}; this looks like a model.onnx/vocab.json "
                f"pair from two different exports -- re-export both together")

        if profile != "strict":
            path = os.path.join(model_dir, "threshold_profiles.json")
            if not os.path.exists(path):
                raise ValueError(
                    f"profile={profile!r} requested but {path} is missing; this "
                    f"model only ships the default 'strict' thresholds")
            with open(path, encoding="utf-8") as f:
                profiles = json.load(f)
            if profile not in profiles:
                raise ValueError(f"unknown profile {profile!r}; available: "
                                 f"{sorted(profiles)}")
            thresholds = profiles[profile]

        return cls(session, vocab, manifest["categories"], manifest["max_len"], thresholds,
                   use_skeleton=bool(manifest.get("use_skeleton", False)),
                   max_len_skeleton=int(manifest.get("max_len_skeleton", 0)),
                   profile=profile, max_scan_chars=max_scan_chars)

    def windows(self, text: str) -> List[str]:
        """Tile the text in overlapping windows of at most ``max_len`` characters.

        Encoding truncates to ``max_len``, which would make the classifier
        trivially bypassable: pad a few hundred characters of ordinary text in
        front of an attack and the attack falls off the end. Every window is
        scored and the per-category maximum is kept. 50% overlap so an attack
        straddling a boundary still lands whole inside some window.

        Every character is covered. An earlier version capped the window count
        and *subsampled* the start offsets evenly across the text, which left
        unscored gaps between the sampled windows and reinstated the bypass in a
        worse form: an injection buried in the middle of ~10k characters of
        ordinary text scored 0.099 and did not fire, while the same text scored
        window-by-window scored 0.999. Exhaustive tiling costs roughly 1.7x at
        40k characters — nothing next to silently skipping three quarters of the
        input. Bound the work with ``max_scan_chars`` if you need to; that
        reports the truncation instead of hiding it.
        """
        if len(text) <= self.max_len:
            return [text]
        stride = max(1, self.max_len // 2)
        starts = range(0, max(1, len(text) - self.max_len + stride), stride)
        return [text[s:s + self.max_len] for s in starts]

    def _clip(self, text: str) -> tuple:
        """Apply ``max_scan_chars`` if one was set. Returns (text, truncated)."""
        if self.max_scan_chars is not None and len(text) > self.max_scan_chars:
            return text[:self.max_scan_chars], True
        return text, False

    def _run(self, match_texts: List[str]) -> np.ndarray:
        # Batched so a single very long input cannot build one enormous tensor:
        # a 1 MB message tiles into ~6k windows, and 6k x 320 int64 is memory the
        # caller never asked us to allocate.
        out = []
        for i in range(0, len(match_texts), _RUN_BATCH):
            chunk = match_texts[i:i + _RUN_BATCH]
            ids = np.array([self.vocab.encode(t, self.max_len) for t in chunk], dtype=np.int64)
            feeds = {"input_ids": ids}
            if self.use_skeleton:
                feeds["input_ids_skeleton"] = np.array(
                    [self.vocab.encode(_skeleton_view(t), self.max_len_skeleton) for t in chunk],
                    dtype=np.int64)
            out.append(self.session.run(["probs"], feeds)[0].astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, len(self.categories)), np.float32)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """(n, len(categories)) sigmoid probabilities, matching the training
        repo's ``CharCNNGuardrail.predict_proba`` exactly (verified by
        scripts/export_cnn_onnx.py and packages/python/tests/test_parity.py).
        Inputs longer than ``max_len`` are scored window by window over the
        whole text and reduced with a per-category max.

        If ``max_scan_chars`` is set, longer inputs are cut to it first. Use
        :meth:`scan` when you need to know whether that happened.
        """
        flat: List[str] = []
        owner: List[int] = []
        for i, t in enumerate(texts):
            clipped, _ = self._clip(t if isinstance(t, str) else str(t))
            for w in self.windows(normalize(clipped).match_text):
                flat.append(w)
                owner.append(i)
        if not flat:
            return np.zeros((len(texts), len(self.categories)), dtype=np.float32)
        probs = self._run(flat)
        out = np.zeros((len(texts), probs.shape[1]), dtype=np.float32)
        for row, i in zip(probs, owner):
            np.maximum(out[i], row, out=out[i])
        return out

    @staticmethod
    def _risk(score: float, threshold: float) -> float:
        """Map a raw sigmoid score onto a threshold-relative 0..1 risk, so that
        0.5 is exactly the decision boundary.

        The raw scores are deliberately *not* calibrated probabilities: training
        weights rare categories heavily, which pushes their scores up across the
        board. A harmless Turkish greeting can read 0.62 for ``insult`` while
        sitting well under that category's 0.75 threshold. ``risk`` is the number
        to show a human or threshold on; ``scores`` is kept for anyone who wants
        the raw model output.
        """
        t = min(max(threshold, 1e-6), 1.0 - 1e-6)
        if score <= t:
            return 0.5 * score / t
        return 0.5 + 0.5 * (score - t) / (1.0 - t)

    def scan(self, text: str) -> Dict[str, object]:
        """Score one text. Returns ``scores``, ``risk``, ``triggered``,
        ``flagged``, ``max_risk`` and ``truncated``.

        ``truncated`` is True only when ``max_scan_chars`` was set and this input
        exceeded it -- meaning part of the text was never scored, and a verdict
        of "clean" covers only the part that was.
        """
        clipped, truncated = self._clip(text if isinstance(text, str) else str(text))
        probs = self.predict_proba([clipped])[0]
        scores = {c: float(p) for c, p in zip(self.categories, probs)}
        risk = {c: self._risk(scores[c], self.thresholds.get(c, 0.5)) for c in self.categories}
        triggered = [c for c in self.categories if risk[c] >= 0.5]
        return {
            "scores": scores,
            "risk": risk,
            "triggered": triggered,
            "flagged": bool(triggered),
            "max_risk": max(risk.values()) if risk else 0.0,
            "truncated": truncated,
        }
