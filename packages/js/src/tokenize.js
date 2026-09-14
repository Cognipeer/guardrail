/**
 * Character vocabulary encode -- JS mirror of `guardrail.char_cnn.CharVocab
 * .encode` from the training repo (same PAD/UNK ids, same left-truncate +
 * right-pad rule; the ONNX graph was traced against this exact encoding).
 */

const PAD = 0;
const UNK = 1;

class CharVocab {
  constructor(stoi) {
    this.stoi = stoi;
  }

  /** @param {Record<string, number>} stoi */
  static fromJSON(json) {
    return new CharVocab(json.stoi);
  }

  /**
   * @param {string} text
   * @param {number} maxLen
   * @returns {number[]}
   */
  encode(text, maxLen) {
    // Code-point iteration, NOT UTF-16 code units (`[...text]`, not
    // `text[i]`/`text.charAt(i)`) -- Python `str` is iterated by code point,
    // and the vocab was built that way. Splitting a surrogate pair in two
    // would silently misalign every id after it.
    const chars = [...text].slice(0, maxLen);
    const ids = chars.map((ch) => (ch in this.stoi ? this.stoi[ch] : UNK));
    while (ids.length < maxLen) ids.push(PAD);
    return ids;
  }
}

module.exports = { CharVocab, PAD, UNK };
