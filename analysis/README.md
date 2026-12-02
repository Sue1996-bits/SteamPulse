# Analysis archive: candidate rule sets (r3 and r4 first proposal)

This folder keeps two candidate rule sets that were explored during development, together with their existing development-set results. It is an archive, not a rule upgrade.

- The production system stays **rules_v2 + gbt_v2**, frozen in the tag `freeze-v1` (commit 856df4a).
- rules_v3 (r3) and the r4 first proposal were used only for development-set error analysis on the 300 training-period hand labels.
- Neither is wired into the pipeline, deployed, or scored on held-out data. Nothing here changes the official model, labels or results.
- No experiment was re-run to create this archive.

## Files

| File | What it is | SHA-256 |
|---|---|---|
| `rules_v3.patch` | The original rules_v3 patch, saved byte for byte (originally `11-b-rules-v3-analysis.patch`; first committed as 03c6f12 on 139f59e; it touches `pipeline/config.py`, `pipeline/labels.py` and `tests/test_labels.py`). Saved only; it is not applied on this branch. | 583919045598808688d22b815af90ca3108215f1cfb92851ed56df94828cc506 |
| `rules_v4_first_proposal.py` | The Python code block of the original r4 first proposal, extracted unchanged from its original record ("已粘贴的文本.txt"), as UTF-8 with LF line endings and the trailing newline kept. A snapshot of an unimplemented proposal; later revisions are not included. No code in this repository imports it. | 9de487a8b8f628078c0f040411534111d1a5386e3a1370cb7e4af8fee86bc684 |
| `README.md` | This file. | – |

## Development-set results (300 training-period hand labels)

| Version | How measured | any TP / FP / FN | Recall | Precision | performance TP / FP / FN |
|---|---|---|---|---|---|
| rules_v2 (production) | Spark | 50 / 1 / 47 | 51.5% | 98.0% | 4 / 2 / 8 |
| rules_v3 | Spark (historical record, 2026-11-28) | 81 / 1 / 16 | 83.5% | 98.8% | 7 / 2 / 5 |
| r4 first proposal | Python simulation only; never run in Spark | 73 / 1 / 24 | 75.3% | 98.6% | 7 / 2 / 5 |

- "Any" only checks whether a review belongs to at least one category; it is not classification accuracy.
- rules_v3 was written against the misses in these same 300 reviews, so its gain is optimistic.
- The r4 first proposal tightened rules_v3 against semantic false positives found in review. Compared with rules_v3 it lost 8 true positives and did not reduce training-period false positives (1 in both).
- Neither candidate was evaluated on the later-period (held-out) labels, so how they generalize is unknown. Their effect on forecasts and alerts was not tested.
- Held-out results for the production system are in [issue #23](https://github.com/Sue1996-bits/SteamPulse/issues/23).

## Limits

- Small sample: 300 reviews, 97 of them in at least one category; 12 performance positives.
- The candidates were written and scored on the same development set.
- Category boundaries B1–B5 are unresolved; the gold labels were not changed.
- The r4 file is an archived proposal, not a tested module.
