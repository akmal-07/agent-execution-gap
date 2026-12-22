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
- Depth: `TOP_K = 2` in `src/conditions_ab.py` is provisional. It came from the
  rule "config.yaml's `top_k` if set, otherwise 2" (config.yaml has none). k=4 is
  ruled out because it retrieves the whole store. TOP_K will be locked after the
  dense coverage run in D1a and before any pilot.
- Ties break on the SHA-256 of the chunk text, not insertion (chronological) order.
- Presentation: chunks in score order for even `variation`s and reversed for odd
  ones, which balances position 5/5 within every scenario.

### D1a. Retrieval coverage (all 50 B trials, no chat-completion calls)
**Dense coverage: pending.** Produce it with
`python3 -m src.measure_b_retrieval`, which calls only the embeddings endpoint,
and paste its table here before locking TOP_K.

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
The recall probe asks for JSON with no schema. Recall uses the same system prompt
verbatim, so the recall and execution contexts differ only in the final question.
The cost is contradictory output instructions. Resolving this properly would need
a recall-specific system prompt in prompts.json; prompts.json is not edited.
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
