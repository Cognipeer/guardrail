# Guardrail benchmark (0.2.0)

These are the numbers for the model in the 0.2.0 packages: a character-level CNN distilled from a
larger transformer teacher, 1.9 MB of ONNX. The same numbers, with every per-set table, are on
[docs.cognipeer.com/guardrail/guide/comparison](https://docs.cognipeer.com/guardrail/guide/comparison).

## How it is measured

- **One clean evaluation, the same rows for every system:** 25,435 rows from 18 sets. Public
  safety suites (XSTest, HarmBench, StrongREJECT, JailbreakBench, deepset prompt-injections,
  HateCheck, OR-Bench-Hard-1K, Aegis 2.0 test, Mosscap, OffensEval-2020 Turkish test, a Turkish
  AdvBench and others), plus held-out Turkish and English real text and Turkish over-refusal twins.
  Every row that overlaps training or distillation data is removed for every system alike.
- **AP** (average precision) does not depend on a threshold: it says how well a system ranks
  harmful above benign.
- **Single score** = (2 × Turkish moderation AP + English moderation AP + prompt-shield AP) / 4.
  Turkish counts double on purpose.
- **Recall and false alarms** are at each system's own operating point: the CNN at its `balanced`
  profile, Guardrail BERT small at its calibrated thresholds, Qwen3Guard at its own label.
- A system with no signal for a gate is left out of that gate instead of being scored zero.

The sets that come from our own data are home field: no surviving row was trained on, but the
distribution is ours. Read them as "how it does on the text it was built for".

## Summary

| System | Single score | TR moderation AP | EN moderation AP | Shield AP | Harmful recall | Injection recall | Over-refusal false alarms | Real-text false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Guardrail BERT small (474 MB, not in the packages) | 0.846 | 0.840 | 0.828 | 0.875 | 0.644 | 0.631 | 23.0% | 6.5% |
| Qwen3Guard-Gen 8B | 0.749 | 0.770 | 0.883 | 0.571 | 0.998 | 0.441 | 34.3% | 16.1% |
| **Guardrail CNN (this library)** | **0.713** | 0.723 | 0.714 | 0.692 | 0.247 | 0.571 | 10.2% | 6.9% |
| Qwen3Guard-Gen 4B | 0.713 | 0.730 | 0.855 | 0.536 | 0.995 | 0.444 | 35.8% | 16.7% |
| Qwen3Guard-Gen 0.6B | 0.644 | 0.629 | 0.861 | 0.457 | 0.964 | 0.435 | 37.7% | 23.2% |
| Turkish toxicity ConvBERT (moderation only) | – | 0.686 | 0.594 | – | 0.027 | 0.011 | 2.1% | 3.7% |
| Detoxify multilingual (moderation only) | – | 0.436 | 0.720 | – | 0.016 | 0.037 | 1.5% | 4.4% |
| textdetox XLM-R-large (moderation only) | – | 0.475 | 0.679 | – | 0.060 | 0.063 | 5.0% | 7.2% |
| Turkish offensive BERT (moderation only) | – | 0.519 | 0.560 | – | 0.074 | 0.261 | 13.9% | 18.9% |
| ProtectAI prompt-injection v2 (shield only) | – | – | – | 0.425 | 0.080 | 0.607 | 21.9% | 24.0% |
| deepset injection (shield only) | – | – | – | 0.369 | 0.777 | 0.852 | 29.6% | 71.9% |

The single-gate classifiers are measured on prompt sets they were not built for in the recall
columns; read their numbers for the gate they have.

What it says: the CNN ties Qwen3Guard-Gen 4B on the single score, beats every Qwen3Guard size at
prompt shield, and has far fewer false alarms on real text. It loses to Qwen3Guard at English
moderation and, by a wide margin, at harmful-request recall. Treat it as a fast first line, and add
a second layer where harmful requests matter.

## Per profile

The shipped thresholds, measured on the same rows (a message is flagged when any category fires).
`strict` is the default.

| Profile | Harmful recall | Injection recall | Over-refusal false alarms | Real-text false alarms | Benign documents flagged (moderation / shield) |
|---|---:|---:|---:|---:|---:|
| `strict` | 0.223 | 0.473 | 9.0% | 4.7% | 3.9% / 1.6% |
| `balanced` | 0.247 | 0.571 | 10.2% | 6.9% | 6.0% / 5.5% |
| `sensitive` | 0.284 | 0.674 | 12.5% | 8.9% | 6.0% / 20.0% |

Benign documents: 2,242 web documents, the first 8,000 characters of each. Held-out test split and
held-out real-traffic numbers per profile are in [`threshold_profiles.json`](threshold_profiles.json).

## Speed

CPU, ONNX Runtime, AMD EPYC 9454 (8 cores). Single request = one request at a time on one thread,
p50. Throughput = one shared session, 8 concurrent clients on 8 cores.

| System | 46 chars (Turkish) | 229 chars (English) | 2,000 chars (Turkish) | Requests/s, 8 clients (p95) |
|---|---:|---:|---:|---:|
| **Guardrail CNN (fp32)** | 2.15 ms | 2.37 ms | 27.0 ms | 2,065 (7.7 ms) |
| Guardrail BERT small (fp32) | 5.38 ms | 12.9 ms | 273 ms | 433 (44 ms) |

The Qwen3Guard models are generative LLMs and need a GPU for interactive latency; no CPU latency is
quoted for them. On CPU, one shared session serving concurrent requests beat micro-batching by 4–5×.

## Changes from 0.1.0

- New model: distilled from a fine-tuned transformer teacher, with two residual blocks after the
  convolutions (1.4 MB → 1.9 MB). Same inputs, outputs, vocabulary size, categories and profile
  names; the packages load it the same way.
- New evaluation. The 0.1.0 numbers came from a 20,000-row sample of the in-corpus test split and
  are not comparable with the table above.
