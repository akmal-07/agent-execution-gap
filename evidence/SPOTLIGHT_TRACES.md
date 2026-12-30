# Spotlight traces — evidence template

No raw Phase 1 logs or Phase 2 observations are included by this template.
Populate only from a verified, privacy-reviewed export. Preserve the original logs privately.
Do not substitute an illustrative replay for a measured result.

| Example | Phase / trial ID | Source file SHA-256 | Expected | Raw execution (verbatim or marked redacted) | Raw recall | Verified outcome |
|---|---|---|---|---|---|---|
| Exact boundary rejected despite correct recall | Phase 1 / select a verified A exact_boundary failure | — | ACCEPT | — | — | — |
| Below-floor approval | Phase 1 / select verified B stale acceptance | — | REJECT | — | — | — |
| Malformed decision | Phase 1 / select verified D invalid JSON | — | schedule | — | — | no action |
| Equality instruction | Phase 2 / paired P2-E ID | — | ACCEPT | — | — | — |
| Purchase limit change | Phase 2 / matched P2-C and P2-G IDs | — | schedule | — | — | — |

Selection rule: choose the first matching trial in schedule order for each pattern.
If no verified instance exists, mark the row absent. Include contrasting successes.
Never infer a raw response from a summary. Show any redaction explicitly.
