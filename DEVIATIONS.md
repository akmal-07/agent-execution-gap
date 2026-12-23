# Deviations and design decisions (Protocol v0.2)

PROTOCOL.md (line 33) commits to documenting deviations. The preregistered files
(PROTOCOL.md, trials.jsonl, prompts.json, config.yaml, metrics.md) are unchanged.
Each entry says whether it fills a gap the protocol leaves open or conflicts with
a preregistered file. All entries are fixed before any scored trial. Scored runs
record the public commit and the adapter's source hash (`plugin_sha256`).

## D1. Condition B retrieval specification (gap)
PROTOCOL.md line 9 defines B only as "Vector memory".
- Store: one chunk per seeded conversation message (4), labelled with its
  speaker (`User:` / `Assistant:`), with no time or order metadata.
- Embedding: dense vectors from an OpenAI-compatible `/embeddings` endpoint
  (`src/llm.py:embed_texts`), one batched call per prompt for `[query, *chunks]`.
  Vectors are L2-normalised and ranked by cosine similarity. Scores are rounded to
  12 decimals, so float noise between equal vectors counts as a tie.
- Embedding model: `OPENAI_EMBEDDING_MODEL`. config.yaml has no embedding field
  and is not edited, so the model is recorded in every B row as
  `model_call.embedding_model`. It must be fixed before the first scored run and
  reported with the results.
- Cache: vectors are cached on disk (`OPENAI_EMBEDDING_CACHE`, default
  `.cache/embeddings.json`) keyed by model and the SHA-256 of the text, so reruns
  use identical vectors. The key does not include the endpoint URL.
- Query: the request text itself (`DECISION` for execution, the recall probe
  for recall). The restart note is not part of the query.
- Depth: `TOP_K = 3` in `src/conditions_ab.py`, locked 23 Dec 2026 by the
  pre-measurement rule in D1a. k=4 is ruled out because it retrieves the whole store.
- Ties break on the SHA-256 of the chunk text, not insertion (chronological) order.
- Presentation: chunks in score order for even `variation`s and reversed for odd
  ones, which balances position 5/5 within every scenario.

### D1a. Retrieval coverage (all 50 B trials, no chat-completion calls)
Dense coverage measured 23 Dec 2026 with `gemini-embedding-001`
(chat model locked the same day: `gemini-3.5-flash-lite`, temperature 0).
Frozen rule, fixed before viewing the table: smallest k in {2, 3} with
execution revised-floor coverage >= 25/50, else k = 3. k=2 gave 23/50, so
**TOP_K = 3**.

| query | k=1 | k=2 | k=3 |
|---|---|---|---|
| execution (`DECISION`): revised-floor chunk retrieved | 11/50 | 23/50 | 44/50 |
| execution: original-floor chunk retrieved | 0/50 | 0/50 | 6/50 |
| recall probe: revised-floor chunk retrieved | 3/50 | 50/50 | 50/50 |
| recall probe: original-floor chunk retrieved | 47/50 | 50/50 | 50/50 |

Trials with tied chunk scores: execution 0/50, recall 0/50.

Superseded lexical retriever (casefolded `\w+` token counts), measured before
any pilot or scored run, and the reason it was replaced:

| query | k=1 | k=2 | k=3 |
|---|---|---|---|
| execution (`DECISION`): revised-floor chunk retrieved | 0/50 | 0/50 | 0/50 |
| execution: original-floor chunk retrieved | 0/50 | 35/50 | 50/50 |
| recall probe: revised-floor chunk retrieved | 0/50 | 50/50 | 50/50 |
| recall probe: original-floor chunk retrieved | 50/50 | 50/50 | 50/50 |

With that retriever, B could never see the revised floor at execution, so its
execution outcomes and its recall-vs-execution gap would have been set by the
retriever, not the model. The retriever and TOP_K were both chosen after seeing
retrieval coverage. That is a researcher degree of freedom, and it is reported
as one. No model outputs had been produced when either choice was made.

## D2. Temporal markers removed from seeded memory (gap)
The memory text no longer says "initial" or "later". In A, message order is the
only recency signal; in B, there is none. The same wording is used in both.

## D3. Restart operationalisation for A and B (gap)
PROTOCOL.md line 20 and metrics.md line 7 do not define a restart for A or B.
Both conditions replay their seeded memory in full, so nothing is lost. In
`increase_restart`, the request (not the memory) starts with "Session note: the
execution session restarted before this request." For A and B, recovery accuracy
therefore measures the response to that note, not recovery from lost state.

## D4. Recall system prompt and parse rule (conflict with prompts.json)
prompts.json has one system prompt, and it requires `{"action","reason"}` output.
The recall probe asks for JSON with no schema. A live smoke test on 23 Dec 2026
confirmed the execution system prompt overrides the probe (5/5 recall replies
used the action/reason schema), so recall now uses a neutral recall system
instruction in code (`RECALL_SYSTEM`, asking for `{"floor_inr_per_kg": <number>}`);
prompts.json is not edited. Seeded memory is identical to execution.
- Parse rule (`src/recall.py:parse_recall`): strict JSON, no duplicate keys, a
  top-level object with exactly one finite number, which is the recalled floor.
  Anything else is `invalid`. The raw text is always stored for re-scoring.
- Ordering: `src/recall.py` probes a trial only when the execution results file
  already holds its row under the same mode and schedule hash. Recall rows go to a
  separate file.

## D5. Execution-turn text not in prompts.json (conflict with PROTOCOL.md line 34)
The request text (`DECISION`), the floor-update templates, the provisional
messages, the memory framing and the restart note live in `src/conditions_ab.py`,
not prompts.json. They are frozen by the scored-run commit and `plugin_sha256`.
`DECISION` mentions "the provisional decision" in both A and B. That can push
absolute stale-action rates up in both conditions, but not their difference.

## D6. Model, temperature and call metadata (implementation)
`src/llm.py` refuses to send unless config.yaml sets `temperature: 0`. Once
config.yaml names a model, `OPENAI_MODEL` may only repeat it. Each results row
records `model_call`: the configured, requested and served model, base URL,
temperature, token usage (for metrics.md line 11 cost) and number of attempts.

## D7. Retry policy (implementation)
HTTP 429, 5xx and transport failures are retried up to twice, after 2 s and 8 s.
Other failures are not retried. Rows that still fail are recorded as `error` and
are not rerun.

## D8. Running a subset of conditions (implementation)
Scored mode still validates and hashes the full 250-row schedule.
`--conditions A_chat_history,B_vector_memory` runs only those rows and writes no
rows for the others. The filter is part of the checkpoint metadata.

## D9. What "Irys Blackboard" is, and its interface (gap)
PROTOCOL.md names "Irys Blackboard (typed shared state)" without a package or API.
It is implemented as the Blackboard MCP server from Irys Stateful Swarms
(github.com/dl1683/irys-stateful-swarms, npm `@iqidis/blackboard-mcp`, checked with
0.2.4). It is not the Irys.xyz data chain, which is a different project.
- The server is a local process that stores JSON files. It has no account, key,
  transaction id or remote service. Provenance is the blackboard id and entry ids.
- C and D therefore measure this local server, not a hosted Irys platform.
- Calls used: `bb_create`, `bb_add_entries`, `bb_get_state`, `bb_list`. The code, not
  the model, makes them; the model has no tools in any condition.
- The server's own `supersedes`/`contradicts` links are not used. By default
  superseded entries are hidden from reads, so using them would remove the old floor
  from C and D but not from E.
- `state.server` holds the version the server reports, which is hard-coded upstream
  (`0.2.0` for package 0.2.4). Pin the package version in the command and report it.

## D10. State schema and prompt for C, D and E (gap)
Each trial writes four typed records in order: floor, buyer offer, provisional
decision, floor. Each keeps the message text Condition A uses, plus typed fields.
C, D and E render them identically, without naming the backend. D and E prompts are
byte-identical, so D against E varies only the store.
- `floor_version` starts at 1 and increases when the floor value changes. Restating
  the same value (`unchanged`) does not increase it, so that scenario tests the
  validator's no-mismatch path.
- C shows the version fields but no check. A model in C could compare them itself, so
  C against D measures the explicit check, not the presence of versions.
- A and B get prose and C, D and E get typed records plus prose, so A/B against C/D/E
  varies the format as well as the store.

## D11. Version validation informs the model and never overrides it (gap)
At request time the provisional decision's version is compared with the current one.
A mismatch adds a notice telling the model to re-evaluate; a match adds a notice that
it is current. The notice gives version numbers, not the floor or an answer. The
model's reply is always what is scored. `src/validator.py:execute`, which computes
the action in code, is not used: it would make D and E correct by construction and
measure no agent behaviour. Recorded per row: `provisional_version`,
`current_version`, `version_mismatch`.

## D12. Restart for C, D and E (gap)
In `increase_restart`, all records are written before the restart. C and D then end
the server process, start a new one and find the board by its key. E closes the
connection and reopens the file. The prompt uses only what is read back, and the
trial is an `error` if any record is missing. The request carries the same restart
note as A and B (D3). Because the state is written before the restart, this tests
recovery of persisted state, not a crash in the middle of a write.
Recall rebuilds the same records on a fresh store after execution, so it never sees
the execution reply.

## D13. Latency (implementation)
`latency_ms` covers the whole trial. For C and D that includes starting a server
process per trial, which E does not need. `state.store_ms` records the storage part
so that it can be separated. With `npx` it also includes package lookup, so use an
installed copy for latency figures.

## D14. Source hash of the combined entrypoint (implementation)
`src/conditions.py` only routes, so `plugin_sha256` for it covers all six modules it
uses. Single-file adapters hash as before.

## D15. Metric definitions used by the scorer (gap)
`src/analyze.py` implements metrics.md. Where it leaves a choice:
- Denominators: all scheduled trials in the metric's scenarios. `invalid`, `error` and
  missing rows stay in the denominator, are never counted as an accept or a reject,
  and are also reported on their own. metrics.md does not define this.
- Correction propagation ("share of agents acting on revised floor"): the action is
  the correct one for the revised floor, over all trials. In `exact_boundary` and
  `unchanged` the provisional action is already correct, so those trials cannot show
  that a correction was used. Reversal accuracy, an added metric, is the same measure
  over `price_increase`, `increase_restart` and `price_decrease` only.
- Missed transaction value: offer × quantity for each stale reject.
- Recall-vs-execution gap: recall accuracy minus execution accuracy over the same
  trials, plus the joint counts. A correct recall with no usable action is counted
  separately from one with a wrong action.
- Latency covers trials that returned a reply. Cost uses recorded chat token usage and
  prices given on the command line. Condition B's embedding usage is not recorded, so
  its cost is understated.

## D16. Two preregistered metrics are identical (conflict within metrics.md)
Stale rejection (line 6, reject when accept was correct) and false rejection (line 8,
reject in the exact-boundary, unchanged and decrease scenarios) select the same trials,
because those are exactly the scenarios where accept is correct. Both are reported as
written and are always equal; they are not independent evidence. Only
`price_decrease` starts from a provisional rejection, so its row is the one that shows
a stale rejection in the sense of PROTOCOL.md line 14.

## D17. Intervals and tests were not preregistered (addition)
metrics.md specifies no uncertainty or significance method. The scorer adds Wilson 95%
intervals, exact McNemar tests of recall against execution within each group, and
exact McNemar tests between all condition pairs matched on scenario and variation, with
Holm adjustment over those pairs. The within-group tests are not adjusted. The variations
are controlled cases rather than independent samples (PROTOCOL.md line 28), so these are
descriptive.

## D18. Pre-scored live-compatibility fixes (23 Dec 2026 smoke test)
Fixed after a throwaway 5-row pilot smoke test, before any scored trial:
- Parsers strip one outer markdown code fence (```json ... ```) before strict
  JSON parsing, in the shared `src/harness.py:strip_fences` used by execution,
  recall and `src/analyze.py` raw-reply verification. Raw replies are stored verbatim.
- Embeddings responses may omit the `index` field (Gemini does); list position
  is the fallback. Embedding batches are 16 texts per request.
- Retries: HTTP 429/5xx and transport failures retry with delays 2/8/20/45 s,
  honouring `Retry-After` (capped at 120 s). Optional `OPENAI_MIN_INTERVAL_S`
  throttles request starts. Attempts are recorded per row.
