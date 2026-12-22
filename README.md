# The ₹15 Deal

When AI agents remember the correction but execute the wrong decision.

A controlled experiment measuring the gap between remembering an updated
instruction and acting on it, in a priced transaction: a buyer's ₹15/kg
offer is provisionally approved or rejected, then the farmer's floor price
changes before execution. Does the system honour the update?

Hypothetical scenario, labelled as such. Built for IRYS Prove & Build
(Challenge 01 research + Challenge 02 engineering).

## Conditions
A chat history · B vector memory · C Irys Blackboard ·
D Irys Blackboard + version validation · E SQLite + version validation

5 conditions × 5 scenarios × 10 variations = 250 preregistered trials.
See PROTOCOL.md. No results claimed yet; preregistration commit precedes
any scored trial.

## Status
The trial harness, validator, and Conditions A–E are implemented. Model
selection and scored runs are pending.

## Conditions A and B

Both adapters pass the system prompt from `prompts.json` verbatim. A replays the
trial's ordered chat turns. B stores one speaker-labelled chunk per message,
embeds the request and chunks with a dense embedding model, retrieves `TOP_K` by
cosine similarity, and shows them in a counterbalanced order. Choices the protocol
leaves open, and the two conflicts with preregistered files, are in
[DEVIATIONS.md](DEVIATIONS.md).

For a live pilot, use an OpenAI-compatible provider. Set `OPENAI_API_KEY`. Set
`OPENAI_MODEL` while `config.yaml` says `model: TBD`; once it names a model, the
variable may only repeat it. Set `OPENAI_BASE_URL` for an alternative endpoint,
including its API prefix such as `/v1`. Requests are refused unless
`config.yaml` sets temperature 0. Each results row records the model, endpoint,
token usage and attempts.

Condition B also needs `OPENAI_EMBEDDING_MODEL`.
`OPENAI_EMBEDDING_BASE_URL` and `OPENAI_EMBEDDING_API_KEY` are optional and fall
back to `OPENAI_BASE_URL` and `OPENAI_API_KEY`. Vectors are cached in
`.cache/embeddings.json` (set `OPENAI_EMBEDDING_CACHE` to move it), so a fully
cached run makes no embedding calls. B rows record `model_call.embedding_model`.

Measure B's retrieval coverage before locking `TOP_K`. This makes embedding calls
only, no chat completions:

```sh
python3 -m src.measure_b_retrieval
```

Run only A and B against the full schedule; other conditions are skipped, not
written. Rerun with the same arguments to resume.

```sh
python3 -m src.harness --pilot --trials trials.jsonl --conditions A_chat_history,B_vector_memory \
  --condition src.conditions_ab:execute_trial --output results/ab-results.jsonl
```

Recall runs afterwards, only for trials that already have an execution row, and
writes to its own file:

```sh
python3 -m src.recall --pilot --trials trials.jsonl --executions results/ab-results.jsonl \
  --probe src.conditions_ab:probe_recall --output results/ab-recall.jsonl
```

## Conditions C, D and E

All three write the same typed records (floor, offer, provisional decision, revised
floor), read them back, and show the model the same text. D and E add a version check
that tells the model when its provisional decision is stale. The model still decides.
See DEVIATIONS.md D9–D14.

C and D use the Irys [Blackboard MCP server](https://github.com/dl1683/irys-stateful-swarms/tree/master/packages/blackboard-mcp),
a local Node.js (18+) process with no key or account. Install it outside this
repository and pin the version:

```sh
npm install --prefix ~/blackboard-mcp @iqidis/blackboard-mcp@0.2.4
export IRYS_BLACKBOARD_COMMAND="node $HOME/blackboard-mcp/node_modules/@iqidis/blackboard-mcp/dist/index.js"
export IRYS_BLACKBOARD_DIR="$PWD/results/irys"
```

Both variables are required for C and D. E needs none; set `SQLITE_STATE_DIR` to keep
its database files, which are otherwise temporary.

## Running all five conditions

```sh
python3 -m src.harness --pilot --trials trials.jsonl \
  --condition src.conditions:execute_trial --output results/pilot.jsonl
python3 -m src.recall --pilot --trials trials.jsonl --executions results/pilot.jsonl \
  --probe src.conditions:probe_recall --output results/pilot-recall.jsonl
```

Add `--conditions C_irys_blackboard,D_irys_version_validation` to the first command to
run a subset.

## Scoring

One command computes every metric in `metrics.md` from a finished scored run:

```sh
python3 -m src.analyze --trials trials.jsonl --executions results/scored.jsonl \
  --recall results/scored-recall.jsonl --out-dir results/analysis
```

It writes `summary.json` and `report.md`. It refuses pilot rows, mismatched schedules,
commits or adapter hashes, duplicates, and results that do not match their raw reply.
Missing, invalid and error rows stay in the denominators. Add
`--input-cost X --output-cost Y` (price per million tokens) for costs. `--allow-pilot`
analyses pilot files and labels the output as unscored. See DEVIATIONS.md D15–D17.

Run the offline suite with `python3 -m pytest -q` (requires pytest).
