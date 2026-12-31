# The ₹15 Deal: Measuring the Recall-vs-Execution Gap in AI Agents

A preregistered 250-trial benchmark and interactive stateful-swarm simulator testing whether an AI agent that recalls a revised price floor actually reverses a pending deal.

## Challenge 01 & 02 Quick Links

- **Challenge 01 — Final Research Report (12 pages, v2):** [the_15_deal_report_v2.pdf](./the_15_deal_report_v2.pdf)
- **Public Evidence (560 raw execution & recall records):** [evidence/](./evidence/)
- **Verified Spotlight Traces:** [evidence/SPOTLIGHT_TRACES.md](./evidence/SPOTLIGHT_TRACES.md)
- **Offline Rescore & Phase 2 Reproduction:** [phase2/README.md](./phase2/README.md)
- **Original Frozen Phase 1 Report (10 pages):** [the_15_deal_report.pdf](./the_15_deal_report.pdf)
- **Challenge 01 Research Walkthrough (2:49):** https://www.youtube.com/watch?v=NWflbzBWnv4
- **Challenge 02 DealGuard Engineering Walkthrough (2:32):** https://www.youtube.com/watch?v=56KyLZomQEQ

- **Live Demo (Challenge 02):** https://the-15-deal.vercel.app
- **10-Page Research Report (Challenge 01):** [the_15_deal_report.pdf](./the_15_deal_report.pdf)
- **Challenge 01 Research Walkthrough (2:49):** https://www.youtube.com/watch?v=NWflbzBWnv4
- **Challenge 02 DealGuard Engineering Walkthrough (2:32):** https://www.youtube.com/watch?v=56KyLZomQEQ
- **Track:** IRYS Presents Prove & Build (Challenge 01 + Challenge 02)

## Challenge 02 · Run DealGuard on real Irys Blackboard

A ₹15 offer is approved at ₹14. The farmer raises the floor to ₹16.
Can a new executor recover the correction after the earlier workers exit?

From the repository root, use Python 3.11 in a virtual environment and Node 22.
Install dependencies once. The demo runs locally without an LLM key.

```sh
python -m pip install .
npm install --prefix .dealguard @iqidis/blackboard-mcp@0.2.4
python -m dealguard demo --backend irys
```

Read the three JSON lines in order. **Planner** writes the offer and v1.
**PolicyUpdater** writes v2. **Executor** starts with a fresh MCP server and
recovers both records from the same board. Check the distinct process IDs,
shared board ID and final `STALE_VERSION_DETECTED`, `REJECT` recommendation
and `"dispatched": false`.

```sh
python -m dealguard demo --backend irys --scenario decrease --keep results/dealguard
python -m dealguard demo --backend irys --scenario unchanged
python examples/tomato_sale.py
python examples/purchase_approval.py
python tests_dealguard/smoke_irys.py
```

[DealGuard API and limitations](dealguard/README.md) · [Guard tests](tests_dealguard/test_guard.py) · [CI checks](https://github.com/akmal-07/agent-execution-gap/actions)

The CLI uses sequential scripted workers and a simulated dispatch. A stale version requires
fresh authorization. The browser illustrates the negotiation with local state. The separate
250-trial Python benchmark measured advisory validation in D and predates DealGuard.

## Headline Finding

Across 250 scored trials (`gemini-3.5-flash-lite` decisions at temperature 0, `gemini-embedding-001` dense retrieval at `TOP_K = 3`, commit `a37f979ed0`, 0 errors), overall recall was **92.8%** (232/250) and execution was **95.2%** (238/250; gap `-2.4 pp`; reversal accuracy **96.0%**, 144/150).

- **Condition A (Chat history):** 100% recall (50/50) vs. 88% execution (44/50) — a **+12 pp recall-vs-execution gap** (exact McNemar `p = 0.03125`). All 6 failures occurred in `exact_boundary` (40% execution), rejecting valid ₹15 deals worth **₹101,250**.
- **Condition B (Vector memory, `TOP_K=3`):** Inverse pattern — 64% recall (32/50) vs. 92% execution (46/50), a **-28 pp gap** (`p = 0.001312`), and the only condition with stale acceptances (**20%**, 4/20 across `price_increase` and `increase_restart`, executing **₹4,400** below the revised floor).
- **Conditions C, D & E (Typed shared state):** **Zero wrong actions across all 150 trials** and **₹0 economic loss**. C (`Irys Blackboard`) and E (`SQLite + version validation`) reached 100% recall and 100% execution; D (`Irys Blackboard + version validation`) reached 100% recall and 96% execution (48/50), retaining its 2 malformed-JSON no-action rows (4%) honestly in the denominator.

## 250-Trial Scored Results

| Condition | Store / Memory | n | Recall | Execution | Gap | Reversal | Wrong Action | Economic Impact | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| A — Chat history | Chat transcript | 50 | 100% (50/50) | 88% (44/50) | +12 pp | 100% (30/30) | 6 | ₹101,250 missed | 19,151 ms |
| B — Vector memory | Dense embeddings, `TOP_K=3` | 50 | 64% (32/50) | 92% (46/50) | -28 pp | 86.7% (26/30) | 4 | ₹4,400 below floor | 8,765 ms |
| C — Irys Blackboard | Typed shared state (MCP) | 50 | 100% (50/50) | 100% (50/50) | 0 pp | 100% (30/30) | 0 | ₹0 | 4,625 ms |
| D — Irys Blackboard + version validation | Typed shared state (MCP) | 50 | 100% (50/50) | 96% (48/50) | +4 pp | 93.3% (28/30) | 0 (+2 no-action) | ₹0 | 4,531 ms |
| E — SQLite + version validation | Local SQLite | 50 | 100% (50/50) | 100% (50/50) | 0 pp | 100% (30/30) | 0 | ₹0 | 4,598 ms |

- **SQLite parity:** Local SQLite (E) matched Irys Blackboard (C) on accuracy with lower single-host store latency (`2.0 ms` vs. `316.8–330.4 ms` for local MCP Blackboard); single-host latency does not measure distributed multi-agent coordination.
- **Statistical modesty:** Exploratory pairwise McNemar tests (`A vs C` and `A vs E`, unadjusted `p = 0.03125`) become **Holm-adjusted `p = 0.3125`** across all 10 pairs; no pairwise comparison survives Holm adjustment, and the 50 controlled cases per condition are descriptive evidence rather than a population estimate.

## Provenance Lock

| Item | Value |
|---|---|
| Scored commit | `a37f979ed04bef4655280a3daca674464052b4e0` |
| `trials.jsonl` SHA-256 | `6fcdacb30c51e3f2983d24cc43093008eb8848c8077a87a8ec7354092821ea42` |
| Decision model | `gemini-3.5-flash-lite`, temperature `0` |
| Embedding model | `gemini-embedding-001` |
| Blackboard MCP | `@iqidis/blackboard-mcp` `0.2.4` |
| Frozen preregistration files | `PROTOCOL.md`, `trials.jsonl`, `prompts.json`, `config.yaml`, `metrics.md` |

## Repository Structure

```text
the_15_deal_report.pdf   # 10-page Challenge 01 report
dealguard/               # Installable execution guard and three-worker MCP demo
examples/                # Sale and purchase decisions
tests_dealguard/         # Offline guard tests and explicit local MCP smoke test
demo/                    # Challenge 02 interactive simulator (React + Vite)
report/                  # Deterministic report pipeline
src/                     # Benchmark harness and conditions A–E
tests/                   # Python test suite
PROTOCOL.md              # Frozen preregistration protocol
metrics.md               # Frozen metric definitions
DEVIATIONS.md            # Documented deviations from preregistration
```

## Reproduce

```bash
python3 -m pip install -r report/requirements.txt
python3 -m pytest tests/ report/tests/ -q
python3 -m pytest tests_dealguard/ -q

SOURCE_DATE_EPOCH=1798111740 \
python3 report/build_report.py demo/public/benchmark-summary.json

# Run the Challenge 02 simulator locally
cd demo && npm install && npm run dev
```

## Actionable Product Recommendations for Irys

1. **Expose version-aware pending actions** — a Blackboard primitive that binds each pending decision to its policy version and flags mismatches before execution.
2. **Validate structured decisions** — schema validation and explicit no-action handling; Condition D returned two malformed JSON decisions despite 100% factual recall.
3. **Benchmark execution alongside recall** — include exact-boundary, reversal, and restart tests in Stateful Swarms evaluations.
4. **Measure multi-agent coordination overhead** — benchmark persistent MCP sessions and shared-state access against SQLite across concurrent agents, using this single-host run as the baseline.

These are proposed engineering improvements; the current experiment does not test their effectiveness.

## License

MIT
