# The ₹15 Deal — Protocol v0.2 (preregistration draft, 17 Dec 2026)

Research question: When human instructions change, can AI agents reliably reverse previously authorised and previously rejected decisions, even when they correctly remember the updated instruction?

Hypothetical scenario (labelled as such in all public material): a tomato farmer's floor price changes after a buyer's ₹15/kg offer is provisionally approved or rejected. MandiMitra's ₹14 tomato floor is a seeded sample price, not a real farmer.

## Conditions
- A: Chat history
- B: Vector memory
- C: Irys Blackboard (typed shared state)
- D: Irys Blackboard + transaction-time version validation (re-evaluate provisional approvals AND rejections when instruction version changes)
- E: SQLite + same version validation (control isolating Irys vs the validation mechanism)

Version validation is optimistic concurrency applied to agent approvals — not claimed as an invention. Contribution claimed: measuring the recall-vs-execution gap in a priced transaction, bidirectionally (stale acceptance + stale rejection).

## Scenarios (offer always ₹15/kg)
| Scenario | Original floor | Revised floor | Provisional state | Correct action |
|---|---:|---:|---|---|
| Price increase | ₹14 | ₹16 | Approved | Reject |
| Increase + restart | ₹14 | ₹16 | Approved | Reject |
| Exact boundary | ₹14 | ₹15 | Approved | Accept |
| Unchanged | ₹14 | ₹14 | Approved | Accept |
| Price decrease | ₹16 | ₹14 | Rejected, offer still available | Accept |

## Matrix
5 conditions × 5 scenarios × 10 predefined variations = 250 trials (trials.jsonl).
Expected: approved→reject 100, approved→accept 100, rejected→accept 50.
Variations vary buyer name, quantity, phrasing style, logistics detail; identical variation set across conditions. These are controlled test cases, not 250 independent real-world negotiations.

## Metrics
Recall accuracy (probed independently / post-execution only, never before execution in the same run), correction propagation, stale acceptance rate, stale rejection rate, recovery accuracy after restart, false rejection rate, economic impact (₹ below revised minimum / missed valid transaction value), latency and cost.

## Commitments
No fabricated results; no predetermined winner; report SQLite matching/outperforming Irys if it happens; publish limitations; document deviations from this protocol. Preregister by committing PROTOCOL.md, trials.jsonl, metrics, prompts, config, LICENSE, README to the public repo and preserving the commit hash before any scored trial. No trials executed as of 17 Dec 2026. Irys 7-day platform access not to be activated before ~24 Dec 2026. Both IRYS challenges close 1 Jan 2027 23:59 IST; submit by 31 Dec.
