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
The trial harness, validator, and Conditions A/B are implemented. Model
selection, Irys integration, and scored runs are pending.

## Conditions A and B

Both adapters pass the system prompt from `prompts.json` verbatim. A
replays the trial's ordered chat turns. B stores three per-trial chunks
(initial floor, offer with its provisional decision, and later floor
message). The protocol does not specify an embedding or retrieval depth,
so B uses normalized word counts, cosine similarity, and `top_k=3`.
All three chunks can appear in the retrieved context, in similarity order
with insertion order for ties. The restart scenario marks the session
restart and reconstructs the seeded memory for the request.

For a live pilot, use an OpenAI-compatible chat-completions provider.
Set `OPENAI_API_KEY` and `OPENAI_MODEL` in the environment. Set
`OPENAI_BASE_URL` for an alternative endpoint, including its API prefix
such as `/v1`. Every request uses temperature 0.

Make a separate A/B pilot schedule and pass it to the harness. Rerun with
the same schedule and output to resume.

```sh
mkdir -p results
python3 - <<'PYTHON'
import json
from pathlib import Path

rows = Path("trials.jsonl").read_text(encoding="utf-8").splitlines()
conditions = {"A_chat_history", "B_vector_memory"}
pilot = [line for line in rows if json.loads(line)["condition"] in conditions]
Path("results/ab-pilot.jsonl").write_text("\n".join(pilot) + "\n", encoding="utf-8")
PYTHON
python3 -m src.harness --pilot --trials results/ab-pilot.jsonl \
  --condition src.conditions_ab:execute_trial --output results/ab-results.jsonl
```

Call `src.conditions_ab.probe_recall(trial)` in an independent run or after
execution. It uses the canonical recall question and the same seeded chat
history or vector chunks, and returns raw recall text. The decision harness
does not invoke it.

Run the offline suite with `python3 -m pytest -q` (requires pytest).
