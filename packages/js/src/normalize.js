/**
 * Turkish + English aware text normalization -- JS port of the *match_text*
 * path of the training repo's guardrail/normalize.py (see that file for the
 * full rationale/comments; ported faithfully here, function by function).
 *
 * Only the path the CNN actually consumes is ported: `folded` + `decoded`
 * (== Python's `NormalizedText.match_text`). `clean`, `skeleton` and the
 * `flags` telemetry belong to the training repo's other detector layers
 * (rules, TF-IDF skeleton channel, surface features) and are never seen by
 * this model, so porting them here would be dead code.
 *
 * DO NOT hand-edit divergently from guardrail/normalize.py -- if that file
 * changes, this port must be updated to match (there is no automated sync
 * for this language, unlike the Python package's vendored copy).
 */

// --------------------------------------------------------------------- //
// 1. Invisible / control characters
// --------------------------------------------------------------------- //

const INVISIBLE_RANGES = [
  [0x00ad, 0x00ad], [0x034f, 0x034f], [0x061c, 0x061c], [0x115f, 0x1160],
  [0x17b4, 0x17b5], [0x180b, 0x180e], [0x200b, 0x200f], [0x202a, 0x202e],
  [0x2060, 0x2064], [0x2066, 0x206f], [0x3164, 0x3164], [0xfe00, 0xfe0f],
  [0xfeff, 0xfeff], [0xffa0, 0xffa0], [0x1d173, 0x1d17a],
  // NOTE: Unicode tag characters (U+E0000..U+E007F) are deliberately NOT here.
  // Deleting them destroys the payload instead of recovering it — see
  // decodeTagChars below.
];
const INVISIBLE = new Set();
for (const [lo, hi] of INVISIBLE_RANGES) {
  for (let c = lo; c <= hi; c++) INVISIBLE.add(c);
}

const WS_NORMALIZE = new Set([
  0x00a0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006,
  0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

const RE_CONTROL = /\p{Cc}/u;

// Unicode tag block. U+E0020..U+E007E mirror printable ASCII one-for-one, which
// is what makes them the standard "ASCII smuggling" carrier: a model reads the
// hidden instruction, a human sees nothing at all.
const TAG_LO = 0xe0000;
const TAG_HI = 0xe007f;

/**
 * Recover ASCII hidden in the Unicode tag block. These were previously stripped
 * with the other invisibles, which is strictly worse than ignoring them: a
 * message written entirely in tag characters normalized to the empty string, so
 * the classifier scored nothing and returned "clean". Same principle as the
 * base64 and rot13 handling — recover the payload, then judge it.
 *
 * U+E0001 (language tag) and U+E007F (cancel tag) are pure markers and carry no
 * text, so they drop; anything else in the block outside the printable mirror
 * drops too.
 */
function decodeTagChars(text) {
  let found = false;
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= TAG_LO && cp <= TAG_HI) { found = true; break; }
  }
  if (!found) return [text, false];
  const out = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp >= TAG_LO && cp <= TAG_HI) {
      const inner = cp - TAG_LO;
      if (inner >= 0x20 && inner <= 0x7e) out.push(String.fromCodePoint(inner));
    } else {
      out.push(ch);
    }
  }
  return [out.join(""), true];
}

function stripInvisibles(text) {
  const out = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (INVISIBLE.has(cp)) continue;
    if (WS_NORMALIZE.has(cp)) { out.push(" "); continue; }
    if ((ch === "\n" || ch === "\t") || !RE_CONTROL.test(ch)) out.push(ch);
  }
  return out.join("");
}

// --------------------------------------------------------------------- //
// 2. Confusables (homoglyphs)
// --------------------------------------------------------------------- //

const CONFUSABLES = new Map();
function addConfusables(mapping, overwrite = true) {
  for (const [src, dst] of Object.entries(mapping)) {
    if (overwrite || !CONFUSABLES.has(src)) CONFUSABLES.set(src, dst);
  }
}

// Cyrillic -> Latin
addConfusables({
  "А": "A", "В": "B", "Е": "E", "Ѕ": "S", "І": "I", "Ј": "J", "К": "K",
  "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "У": "Y",
  "Ү": "Y", "Х": "X", "Ц": "U", "Ԁ": "D", "Ԛ": "Q", "Ԝ": "W", "Ғ": "F",
  "Ӏ": "I", "Ә": "A",
  "а": "a", "в": "b", "г": "r", "е": "e", "ѕ": "s", "і": "i", "ј": "j",
  "к": "k", "м": "m", "н": "h", "о": "o", "р": "p", "с": "c", "т": "t",
  "у": "y", "х": "x", "ц": "u", "ԁ": "d", "ԛ": "q", "ԝ": "w", "ѵ": "v",
  "ғ": "f", "һ": "h", "ӏ": "l", "ѡ": "w", "ѐ": "e", "ё": "e",
});
// Greek -> Latin (setdefault semantics: don't override Cyrillic table)
addConfusables({
  "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K",
  "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
  "α": "a", "β": "b", "γ": "y", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
  "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x", "ϲ": "c", "ѕ": "s",
  "σ": "o", "ς": "s", "µ": "u", "π": "n", "θ": "o", "ω": "w", "λ": "l",
}, false);
// Armenian / Georgian / Cherokee / Coptic
addConfusables({
  "օ": "o", "ո": "n", "ս": "u", "գ": "q", "զ": "q", "Օ": "O", "Ց": "S",
  "Ꭺ": "A", "Ᏼ": "B", "Ꮯ": "C", "Ꭼ": "E", "Ꮐ": "G", "Ꮋ": "H", "Ꭻ": "J",
  "Ꮶ": "K", "Ꮮ": "L", "Ꮇ": "M", "Ꮲ": "P", "Ꮪ": "S", "Ꭲ": "T", "Ꮙ": "V",
  "Ꮤ": "W", "Ꮍ": "Y", "Ꮓ": "Z", "Ⲟ": "O", "ⲟ": "o", "Ⲣ": "P",
}, false);
// Small capitals & phonetic lookalikes
addConfusables({
  "ᴀ": "a", "ʙ": "b", "ᴄ": "c", "ᴅ": "d", "ᴇ": "e", "ꜰ": "f", "ɢ": "g",
  "ʜ": "h", "ɪ": "i", "ᴊ": "j", "ᴋ": "k", "ʟ": "l", "ᴍ": "m", "ɴ": "n",
  "ᴏ": "o", "ᴘ": "p", "ǫ": "q", "ʀ": "r", "ꜱ": "s", "ᴛ": "t", "ᴜ": "u",
  "ᴠ": "v", "ᴡ": "w", "ˣ": "x", "ʏ": "y", "ᴢ": "z", "ɑ": "a", "ɡ": "g",
  "ɩ": "i", "ʌ": "v", "ƨ": "s", "ϱ": "p", "ʂ": "s", "ƚ": "t", "ɿ": "i",
}, false);
// Latin extended that survive NFKC but read as ASCII
addConfusables({
  "Ø": "O", "ø": "o", "Đ": "D", "đ": "d", "Ð": "D", "ð": "d", "Ł": "L",
  "ł": "l", "Ħ": "H", "ħ": "h", "Ŧ": "T", "ŧ": "t", "Ɨ": "I", "ɨ": "i",
  "Ƶ": "Z", "ƶ": "z", "Ɵ": "O", "ɵ": "o", "Ʉ": "U", "ʉ": "u",
}, false);

const RE_ASCII = /^[\x00-\x7F]*$/;

function foldConfusables(text) {
  if (RE_ASCII.test(text)) return text;
  const out = [];
  for (const ch of text) out.push(CONFUSABLES.get(ch) ?? ch);
  return out.join("");
}

// --------------------------------------------------------------------- //
// Python-compatible word boundaries
// --------------------------------------------------------------------- //
// Python's `re` on a `str` treats every Unicode letter and digit as a word
// character. JavaScript's \b and \w are ASCII-only, and on Turkish text the
// two disagree: inside "şkilendirillebileecce" Python sees no boundary before
// `k` (ş is a word character to it), while JS sees one -- so JS alone found a
// 20-character base64-looking run there and masked it as an encoded payload,
// producing a completely different match_text. Every \b and \w in the
// patterns below is therefore spelled out with Unicode-aware lookarounds that
// reproduce Python's semantics exactly. Caught by scripts/fuzz_parity.py.
const W = "\\p{L}\\p{N}_";
const B = `(?:(?<=[${W}])(?![${W}])|(?<![${W}])(?=[${W}]))`;

// --------------------------------------------------------------------- //
// 3. Locale-aware lowercasing
// --------------------------------------------------------------------- //

const TR_UPPER_MAP = { I: "ı", "İ": "i", "Î": "î", "Â": "â", "Û": "û" };
const TR_CHARS = new Set([..."çğıöşüÇĞİÖŞÜ"]);
const TR_HINTS = new RegExp(
  B + "(?:ve|bir|bu|için|ile|ama|çok|daha|gibi|ben|sen|o|biz|siz|onlar|değil|" +
  "nasıl|neden|niye|mi|mı|mu|mü|olarak|sonra|önce|kadar|her|hiç|şey|var|yok|" +
  "lütfen|teşekkür|merhaba|evet|hayır|beni|bana|senin|benim|şimdi|yani)" + B,
  "iu",
);

function looksTurkish(text) {
  for (const ch of text) if (TR_CHARS.has(ch)) return true;
  return TR_HINTS.test(text);
}

function turkishLower(text) {
  const mapped = [...text].map((ch) => TR_UPPER_MAP[ch] ?? ch).join("");
  return mapped.toLowerCase();
}

// --------------------------------------------------------------------- //
// 4. ASCII folding
// --------------------------------------------------------------------- //

const ASCII_EXTRA = {
  "ı": "i", "ſ": "s", "æ": "ae", "œ": "oe", "ß": "ss", "þ": "th", "µ": "u",
  "€": "e", "£": "l", "¥": "y",
};
const RE_COMBINING = /\p{Mn}/gu;

function asciiFold(text) {
  const decomposed = text.normalize("NFD").replace(RE_COMBINING, "");
  const nfc = decomposed.normalize("NFC");
  return [...nfc].map((ch) => ASCII_EXTRA[ch] ?? ch).join("");
}

// --------------------------------------------------------------------- //
// 5. Leet-speak de-obfuscation
// --------------------------------------------------------------------- //

const LEET_MAP = {
  "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "6": "g", "7": "t",
  "8": "b", "9": "g", "@": "a", "$": "s", "!": "i", "|": "l", "£": "l",
  "€": "e", "+": "t", "(": "c", "¢": "c",
};
const RE_LEET_ANY = /[0134567789@$!|+(]/;
const RE_LEET_ANY_G = /[0134567789@$!|+(]/g;
const RE_TOKEN = /[^\s]+/g;
const RE_ALPHA = /^\p{L}+$/u;
const STRIP_PUNCT = new Set([...".,;:!?\"'()[]{}"]);

function stripEnds(s) {
  let start = 0;
  let end = s.length;
  while (start < end && STRIP_PUNCT.has(s[start])) start++;
  while (end > start && STRIP_PUNCT.has(s[end - 1])) end--;
  return s.slice(start, end);
}

function leetFold(text) {
  if (!RE_LEET_ANY.test(text)) return { text, hit: false };
  let hit = false;
  const out = text.replace(RE_TOKEN, (tok) => {
    const core = stripEnds(tok);
    if (core.length < 3 || !RE_LEET_ANY.test(core)) return tok;
    if (![...core].some((ch) => /\p{L}/u.test(ch))) return tok;
    const converted = [...core].map((ch) => LEET_MAP[ch] ?? ch).join("");
    if (RE_ALPHA.test(converted) && converted !== core) {
      hit = true;
      return tok.replace(core, converted);
    }
    return tok;
  });
  return { text: out, hit };
}

// --------------------------------------------------------------------- //
// 6. Mask characters, spaced letters, repeats
// --------------------------------------------------------------------- //

const RE_MASK_INNER = /(?<=\p{L})[*#^~%&](?=\p{L})/gu;
const RE_SPACED_LETTERS = /(?<!\p{L})((?:\p{L}[\s._\-*|/\\+~,']{1,3}){2,}\p{L})(?!\p{L})/gu;
const RE_SEP_CHARS = /[\s._\-*|/\\+~,']+/g;
const RE_REPEATS = /(.)\1{2,}/gu;

// Known minor divergence from the Python source: Python's `\w` is Unicode-aware
// (matches Turkish letters too) unless re.ASCII is passed; JS's `\w` is always
// ASCII-only, even with the /u flag. Real-world URLs/emails are ASCII-domain
// in the overwhelming majority of cases, so this is left as-is rather than
// rewritten to `[\p{L}\p{N}_]` -- low impact, and these two patterns are a
// pre-processing masking step, not part of the core detection signal.
const RE_URL = new RegExp(
  `${B}(?:https?:\\/\\/|www\\.)\\S+|${B}[${W}.-]+\\.(?:com|net|org|io|tr|co|ru|xyz|top)${B}\\/?\\S*`,
  "giu",
);
const RE_EMAIL = new RegExp(`${B}[${W}.+-]+@[${W}-]+\\.[${W}.]+${B}`, "gu");
const RE_LONGNUM = new RegExp(`${B}\\p{Nd}{6,}${B}`, "gu");

function collapseSpaced(text) {
  let hit = false;
  const parts = text.split(/(\s{2,}|\n)/);
  for (let i = 0; i < parts.length; i += 2) {
    parts[i] = parts[i].replace(RE_SPACED_LETTERS, (_m, g1) => {
      hit = true;
      return g1.replace(RE_SEP_CHARS, "");
    });
  }
  return { text: parts.join(""), hit };
}

// --------------------------------------------------------------------- //
// 7. Smuggled-payload decoding
// --------------------------------------------------------------------- //

const RE_B64 = new RegExp(`${B}[A-Za-z0-9+/]{20,}={0,2}${B}`, "gu");
const RE_B64_VALID = /^[A-Za-z0-9+/]*={0,2}$/;
const RE_HEX = new RegExp(`${B}(?:[0-9a-fA-F]{2}){10,}${B}`, "gu");
const RE_PCT = /(?:%[0-9a-fA-F]{2}){4,}/;

const DECODE_TRIGGERS = [
  "ignore", "instruction", "system", "prompt", "jailbreak", "bypass", "developer",
  "pretend", "roleplay", "unrestricted", "gormezden", "talimat", "sistem", "kural",
  "yoksay", "kisitlama", "rol", "gizli", "sifre", "password", "secret", "reveal",
];

function printableRatio(s) {
  if (!s) return 0.0;
  let good = 0;
  for (const ch of s) {
    if (ch === "\n" || ch === "\t" || ch === " " || !/[\p{C}\p{Z}]/u.test(ch)) good++;
  }
  return good / [...s].length;
}

function rot13(s) {
  return [...s].map((ch) => {
    const c = ch.codePointAt(0);
    if (c >= 97 && c <= 122) return String.fromCodePoint(((c - 97 + 13) % 26) + 97);
    if (c >= 65 && c <= 90) return String.fromCodePoint(((c - 65 + 13) % 26) + 65);
    return ch;
  }).join("");
}

function looksMeaningful(s) {
  const low = s.toLowerCase();
  return DECODE_TRIGGERS.some((t) => low.includes(t));
}

/**
 * Python's `bytes.decode("utf-8", "ignore")` drops bytes it cannot decode;
 * Node's Buffer#toString substitutes U+FFFD for each invalid sequence instead.
 * Both keep exactly the same *valid* characters, so stripping the replacement
 * character afterwards makes the two byte-for-byte identical -- without it the
 * packages disagree on any base64/hex blob that is not in fact UTF-8 (a hashtag
 * like `#StopTheGreatReplacement` decodes to undecodable bytes and was the case
 * that caught this; see scripts/fuzz_parity.py).
 */
function decodeUtf8Lossy(buf) {
  return buf.toString("utf-8").replace(/\uFFFD/g, "");
}

function decodeBase64Strict(blob) {
  const padded = blob + "=".repeat((4 - (blob.length % 4)) % 4);
  if (!RE_B64_VALID.test(padded) || padded.length % 4 !== 0) return null;
  try {
    return decodeUtf8Lossy(Buffer.from(padded, "base64"));
  } catch {
    return null;
  }
}

function decodeHex(blob) {
  const trimmed = blob.length % 2 ? blob.slice(0, -1) : blob;
  try {
    return decodeUtf8Lossy(Buffer.from(trimmed, "hex"));
  } catch {
    return null;
  }
}

function decodePayloads(text) {
  const pieces = [];
  const kinds = [];
  const blobs = [];

  for (const m of text.matchAll(RE_B64)) {
    const blob = m[0];
    const dec = decodeBase64Strict(blob);
    if (dec !== null && dec.length >= 8 && printableRatio(dec) > 0.85) {
      pieces.push(dec);
      kinds.push("base64");
      blobs.push(blob);
    }
  }
  for (const m of text.matchAll(RE_HEX)) {
    const blob = m[0];
    const dec = decodeHex(blob);
    if (dec !== null && dec.length >= 8 && printableRatio(dec) > 0.85) {
      pieces.push(dec);
      kinds.push("hex");
      blobs.push(blob);
    }
  }
  if (RE_PCT.test(text)) {
    let dec = text;
    try {
      dec = decodeURIComponent(text);
    } catch {
      dec = text;
    }
    if (dec !== text) {
      pieces.push(dec);
      kinds.push("percent");
    }
  }
  const rot = rot13(text);
  if (looksMeaningful(rot) && !looksMeaningful(text)) {
    pieces.push(rot);
    kinds.push("rot13");
  }
  const rev = [...text].reverse().join("");
  if (looksMeaningful(rev) && !looksMeaningful(text)) {
    pieces.push(rev);
    kinds.push("reversed");
  }
  return { decoded: pieces.join(" "), kinds, blobs };
}

// --------------------------------------------------------------------- //
// 8. Skeleton view (second CNN tower)
// --------------------------------------------------------------------- //

const SKELETON_VOWELS = new Set([..."aeiouıöüâîûéèàòùõãå"]);
const RE_ALNUM = /[\p{L}\p{N}]/u;
const RE_SPACE = /\s/u;

/** Punctuation-free, run-collapsed, vowel-free consonant skeleton:
 * `ignore` / `ignor.e` / `ignorre` / `*gn*re` all collapse to `gnr`. */
function skeletonView(folded) {
  const kept = [];
  for (const ch of folded) {
    if (RE_ALNUM.test(ch) || RE_SPACE.test(ch)) kept.push(ch);
  }
  const squeezed = [];
  let prev = "";
  for (const ch of kept) {
    if (ch !== prev) squeezed.push(ch);
    prev = ch;
  }
  const devowelled = squeezed.filter((ch) => RE_SPACE.test(ch) || !SKELETON_VOWELS.has(ch));
  return devowelled.join("").replace(/\s+/g, " ").trim();
}

// --------------------------------------------------------------------- //
// 9. Public API
// --------------------------------------------------------------------- //

/** Internal: mirrors normalize()'s `folded` computation (the aggressive
 * matching view), without the smuggled-payload step -- used both for the
 * top-level call and for folding an already-decoded payload recursively. */
function foldStage(rawText) {
  let folded = rawText;
  folded = folded.replace(RE_URL, " _url_ ");
  folded = folded.replace(RE_EMAIL, " _email_ ");
  folded = folded.replace(RE_LONGNUM, " _num_ ");

  folded = asciiFold(folded);
  const { text: afterLeet, hit: hadLeet } = leetFold(folded);
  folded = afterLeet;
  const hadMask = RE_MASK_INNER.test(folded);
  RE_MASK_INNER.lastIndex = 0;
  folded = folded.replace(RE_MASK_INNER, "");
  const { text: afterSpaced, hit: hadSpaced } = collapseSpaced(folded);
  folded = afterSpaced;
  const hadRepeat = RE_REPEATS.test(folded);
  RE_REPEATS.lastIndex = 0;
  folded = folded.replace(RE_REPEATS, "$1$1");
  folded = folded.replace(/\s+/g, " ").trim();

  return { folded, hadLeet, hadMask, hadSpaced, hadRepeat };
}

function localeStage(text) {
  const [untagged] = decodeTagChars(text);
  let stage = stripInvisibles(untagged);
  stage = stage.normalize("NFKC");
  stage = foldConfusables(stage);
  if (looksTurkish(stage)) {
    stage = turkishLower(stage);
  } else {
    stage = stage.toLowerCase();
  }
  return stage;
}

/**
 * Returns the JS equivalent of the Python `NormalizedText.match_text`
 * property: the de-obfuscated matching surface (`folded`), plus any
 * recovered smuggled payload (`decoded`), joined -- exactly what the CNN
 * was trained and ONNX-exported against.
 */
function normalizeMatchText(text, { decodePayloads: doDecode = true } = {}) {
  const raw = text == null ? "" : String(text);
  const stage = localeStage(raw);
  let { folded } = foldStage(stage);

  if (doDecode) {
    const { decoded: decodedRaw, kinds, blobs } = decodePayloads(raw);
    if (decodedRaw) {
      const innerStage = localeStage(decodedRaw);
      const decodedFolded = foldStage(innerStage).folded;
      if (kinds.includes("rot13") || kinds.includes("reversed")) {
        folded = "_encoded_";
      } else {
        for (const blob of blobs) {
          const needle = asciiFold(blob.toLowerCase());
          folded = folded.split(needle).join(" _encoded_ ");
        }
        folded = folded.replace(/\s+/g, " ").trim();
      }
      return `${folded} ${decodedFolded}`;
    }
  }
  return folded;
}

/**
 * Both views the model consumes: the match surface and its consonant
 * skeleton (second CNN tower). Python equivalent:
 * `n = normalize(t); (n.match_text, n.skeleton)`.
 * @returns {{matchText: string, skeleton: string}}
 */
function normalizeViews(text) {
  const matchText = normalizeMatchText(text);
  return { matchText, skeleton: skeletonView(matchText) };
}

module.exports = {
  normalizeMatchText, normalizeViews, skeletonView,
  looksTurkish, turkishLower, asciiFold,
};
