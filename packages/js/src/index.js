/**
 * Guardrail: loads the bundled ONNX model (no network) and scores text
 * through the same normalize -> char-CNN path the model was trained and
 * exported with (see ../../../scripts/export_cnn_onnx.py and
 * ../../../guardrail/char_cnn.py in the training repo).
 */

const fs = require("fs");
const path = require("path");
const ort = require("onnxruntime-node");

const { normalizeMatchText, skeletonView } = require("./normalize");
const { CharVocab } = require("./tokenize");

const DEFAULT_MODEL_DIR = path.join(__dirname, "..", "model");
// Windows per ONNX call — keeps peak memory bounded on very long inputs.
const RUN_BATCH = 256;

class Guardrail {
  constructor(session, vocab, categories, maxLen, thresholds, useSkeleton = false, maxLenSkeleton = 0, profile = "strict", maxScanChars = null) {
    this.session = session;
    this.vocab = vocab;
    this.categories = categories;
    this.maxLen = maxLen;
    this.thresholds = thresholds;
    this.useSkeleton = useSkeleton;
    this.maxLenSkeleton = maxLenSkeleton;
    this.profile = profile;
    this.maxScanChars = maxScanChars;
  }

  /**
   * Load from the model bundled in the package, or from `modelDir` if given
   * (e.g. a locally-provisioned copy for an air-gapped deploy).
   *
   * `profile` picks a false-positive budget rather than a raw cutoff.
   * `sexual`, `violence`, `self_harm` and `illegal` are identical in every
   * profile — they already sit under 0.5% false positives and are where a miss
   * is the expensive failure. What moves is the prompt shield plus `insult`
   * and `hate`, the two noisiest labels in the corpus.
   *
   * - `"strict"` (default) — ~1% false positives on the shield, ~2% on the two
   *   noisy labels. Flags 1 of the 124 hand-written must-not-flag strings in
   *   the training repository's regression suite (a benign Turkish
   *   creative-writing prompt, misread as `prompt_injection`). The right
   *   choice for a public-facing chat assistant, where a wrongly-blocked
   *   customer message is the visible failure.
   * - `"balanced"` — ~2% / ~4%, meaningfully higher recall.
   * - `"sensitive"` — ~5% on the shield and no cap on the noisy labels. For an
   *   assistant wired to private data or tools, where a missed injection costs
   *   more than a reviewed false alarm.
   *
   * Deliberately *not* the F1-optimal point: F1 weighs a false positive and a
   * false negative equally, which on this prevalence blocks ordinary annoyed
   * customers, and it shifts unpredictably between retrains.
   *
   * Throws for an unknown profile, and for any profile but `"strict"` if the
   * model predates the feature — quietly returning different thresholds than
   * the caller asked for is what would make the option untrustworthy.
   *
   * `maxScanChars` bounds the work done per input. The default is `null` —
   * every character is scanned, because *any* cap means text past it is never
   * looked at, which is exactly the bypass this class had before. Set it only
   * if you need a latency ceiling, and read `truncated` on the result.
   *
   * @param {{modelDir?: string, profile?: "strict"|"balanced"|"sensitive", maxScanChars?: number|null}} [opts]
   */
  static async load(opts = {}) {
    const modelDir = opts.modelDir || DEFAULT_MODEL_DIR;
    const profile = opts.profile || "strict";
    const maxScanChars = opts.maxScanChars == null ? null : Number(opts.maxScanChars);
    const session = await ort.InferenceSession.create(path.join(modelDir, "model.onnx"), {
      executionProviders: ["cpu"],
    });
    const vocab = CharVocab.fromJSON(
      JSON.parse(fs.readFileSync(path.join(modelDir, "vocab.json"), "utf-8")),
    );
    const manifest = JSON.parse(fs.readFileSync(path.join(modelDir, "manifest.json"), "utf-8"));
    let thresholds = JSON.parse(fs.readFileSync(path.join(modelDir, "thresholds.json"), "utf-8"));

    // Absent on models exported before this check existed (backward compatible);
    // when present it must match, or a mismatched vocab.json silently turns into
    // an out-of-range ONNX Gather crash on some inputs instead of a clear error.
    const vocabSize = Object.keys(vocab.stoi).length;
    if (manifest.vocab_size != null && manifest.vocab_size !== vocabSize) {
      throw new Error(
        `vocab.json has ${vocabSize} entries but manifest.json expects ` +
        `${manifest.vocab_size}; this looks like a model.onnx/vocab.json pair from ` +
        "two different exports -- re-export both together",
      );
    }

    if (profile !== "strict") {
      const p = path.join(modelDir, "threshold_profiles.json");
      if (!fs.existsSync(p)) {
        throw new Error(
          `profile="${profile}" requested but ${p} is missing; this model only ` +
          "ships the default 'strict' thresholds",
        );
      }
      const profiles = JSON.parse(fs.readFileSync(p, "utf-8"));
      if (!(profile in profiles)) {
        throw new Error(
          `unknown profile "${profile}"; available: ${Object.keys(profiles).sort().join(", ")}`,
        );
      }
      thresholds = profiles[profile];
    }

    return new Guardrail(
      session, vocab, manifest.categories, manifest.max_len, thresholds,
      Boolean(manifest.use_skeleton), Number(manifest.max_len_skeleton || 0), profile, maxScanChars,
    );
  }

  /**
   * @param {string[]} texts
   * @returns {Promise<number[][]>} (n, len(categories)) sigmoid probabilities,
   * matching the training repo's `CharCNNGuardrail.predict_proba` exactly
   * (verified by scripts/export_cnn_onnx.py and packages/python/tests/
   * test_parity.py, and packages/js/test/parity.mjs against both).
   */
  /**
   * Overlapping windows of at most `maxLen` characters. Encoding truncates to
   * `maxLen`, which would make the classifier trivially bypassable: pad a few
   * hundred characters of ordinary text in front of an attack and the attack
   * falls off the end. Every window is scored and the per-category maximum
   * kept; 50% overlap so an attack straddling a boundary still lands whole
   * inside some window.
   */
  windows(text) {
    // Code points, not UTF-16 code units: Python slices str by code point, so a
    // single emoji (a surrogate pair in JS) shifts every later window boundary
    // and the two packages score different text. Caught by scripts/fuzz_parity.py.
    //
    // Every character is covered. An earlier version capped the window count and
    // *subsampled* the start offsets evenly across the text, leaving unscored
    // gaps: an injection buried in the middle of ~10k characters scored 0.099
    // and did not fire, while the same text scored window-by-window scored
    // 0.999. Bound the work with maxScanChars instead — that reports the
    // truncation rather than hiding it.
    const cps = Array.from(text);
    if (cps.length <= this.maxLen) return [text];
    const stride = Math.max(1, Math.floor(this.maxLen / 2));
    const out = [];
    for (let s = 0; s < Math.max(1, cps.length - this.maxLen + stride); s += stride) {
      out.push(cps.slice(s, s + this.maxLen).join(""));
    }
    return out;
  }

  /** Apply maxScanChars if one was set. Returns [text, truncated]. */
  _clip(text) {
    const t = text == null ? "" : String(text);
    if (this.maxScanChars != null) {
      const cps = Array.from(t);
      if (cps.length > this.maxScanChars) {
        return [cps.slice(0, this.maxScanChars).join(""), true];
      }
    }
    return [t, false];
  }

  async _run(matchTexts) {
    // Batched so a single very long input cannot build one enormous tensor.
    if (matchTexts.length > RUN_BATCH) {
      const rows = [];
      for (let i = 0; i < matchTexts.length; i += RUN_BATCH) {
        rows.push(...(await this._runBatch(matchTexts.slice(i, i + RUN_BATCH))));
      }
      return rows;
    }
    return this._runBatch(matchTexts);
  }

  async _runBatch(matchTexts) {
    const n = matchTexts.length;
    const data = new BigInt64Array(n * this.maxLen);
    for (let i = 0; i < n; i++) {
      const ids = this.vocab.encode(matchTexts[i], this.maxLen);
      for (let j = 0; j < this.maxLen; j++) data[i * this.maxLen + j] = BigInt(ids[j]);
    }
    // int64 input requires BigInt64Array -- a plain Number/Int32Array tensor
    // will not match the graph's expected dtype.
    const feeds = { input_ids: new ort.Tensor("int64", data, [n, this.maxLen]) };
    if (this.useSkeleton) {
      const sdata = new BigInt64Array(n * this.maxLenSkeleton);
      for (let i = 0; i < n; i++) {
        const ids = this.vocab.encode(skeletonView(matchTexts[i]), this.maxLenSkeleton);
        for (let j = 0; j < this.maxLenSkeleton; j++) sdata[i * this.maxLenSkeleton + j] = BigInt(ids[j]);
      }
      feeds.input_ids_skeleton = new ort.Tensor("int64", sdata, [n, this.maxLenSkeleton]);
    }
    const out = await this.session.run(feeds);
    const flat = out.probs.data;
    const nCats = this.categories.length;
    const rows = [];
    for (let i = 0; i < n; i++) rows.push(Array.from(flat.slice(i * nCats, (i + 1) * nCats)));
    return rows;
  }

  async predictProba(texts) {
    const flat = [];
    const owner = [];
    texts.forEach((t, i) => {
      const [clipped] = this._clip(t);
      for (const w of this.windows(normalizeMatchText(clipped))) {
        flat.push(w);
        owner.push(i);
      }
    });
    if (flat.length === 0) {
      return texts.map(() => this.categories.map(() => 0));
    }
    const rows = await this._run(flat);
    const out = texts.map(() => this.categories.map(() => 0));
    rows.forEach((row, k) => {
      const i = owner[k];
      row.forEach((v, j) => { if (v > out[i][j]) out[i][j] = v; });
    });
    return out;
  }

  /**
   * @param {string} text
   * @returns {Promise<{scores: Record<string, number>, triggered: string[], flagged: boolean}>}
   */
  /**
   * Map a raw sigmoid score onto a threshold-relative 0..1 risk, so 0.5 is
   * exactly the decision boundary. Raw scores are deliberately not calibrated
   * probabilities (rare categories are weighted heavily in training, which
   * lifts their scores across the board), so `risk` is the number to show a
   * human or threshold on; `scores` stays available as the raw model output.
   */
  static risk(score, threshold) {
    const t = Math.min(Math.max(threshold, 1e-6), 1 - 1e-6);
    return score <= t ? (0.5 * score) / t : 0.5 + (0.5 * (score - t)) / (1 - t);
  }

  async scan(text) {
    const [clipped, truncated] = this._clip(text);
    const [probs] = await this.predictProba([clipped]);
    const scores = {};
    const risk = {};
    this.categories.forEach((c, i) => {
      scores[c] = probs[i];
      risk[c] = Guardrail.risk(probs[i], this.thresholds[c] ?? 0.5);
    });
    const triggered = this.categories.filter((c) => risk[c] >= 0.5);
    return {
      scores,
      risk,
      triggered,
      flagged: triggered.length > 0,
      maxRisk: Math.max(...this.categories.map((c) => risk[c])),
      truncated,
    };
  }
}

module.exports = { Guardrail };
