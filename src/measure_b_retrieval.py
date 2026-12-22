"""Condition B retrieval coverage (DEVIATIONS.md D1a). Embeddings only: no chat calls.

    python3 -m src.measure_b_retrieval [--trials trials.jsonl]

Needs OPENAI_EMBEDDING_MODEL (and a key unless every text is already cached).
"""
import argparse
import json
from pathlib import Path

if __package__:
    from . import conditions_ab, llm
else:
    import conditions_ab
    import llm

KS = (1, 2, 3)
ORIGINAL, REVISED = 0, 3  # positions in conditions_ab.memory_chunks()


def coverage(trials):
    """Counts of B trials whose top-k contains each floor chunk, per query and k."""
    trials = [t for t in trials if t["condition"] == "B_vector_memory"]
    queries = {"execution": conditions_ab.DECISION,
               "recall": json.loads(conditions_ab.PROMPTS.read_text(encoding="utf-8"))["recall_probe"]}
    texts = list(queries.values()) + [c for t in trials for c in conditions_ab.memory_chunks(t)]
    model = llm.embed_texts(list(dict.fromkeys(texts))).model  # one prefetch fills the cache
    counts = {(q, k, floor): 0 for q in queries for k in KS for floor in ("revised", "original")}
    ties = dict.fromkeys(queries, 0)
    for trial in trials:
        chunks = conditions_ab.memory_chunks(trial)
        for name, query in queries.items():
            scores, _ = conditions_ab.similarities(query, chunks)
            ties[name] += len(set(scores)) < len(scores)
            for k in KS:
                top = conditions_ab.rank(chunks, scores, k)
                counts[(name, k, "revised")] += chunks[REVISED] in top
                counts[(name, k, "original")] += chunks[ORIGINAL] in top
    return len(trials), model, counts, ties


def table(n, model, counts, ties):
    label = {("execution", "revised"): "execution (`DECISION`): revised-floor chunk retrieved",
             ("execution", "original"): "execution: original-floor chunk retrieved",
             ("recall", "revised"): "recall probe: revised-floor chunk retrieved",
             ("recall", "original"): "recall probe: original-floor chunk retrieved"}
    lines = [f"Embedding model: `{model}`; {n} B trials; TOP_K in use: {conditions_ab.TOP_K}", "",
             "| query | " + " | ".join(f"k={k}" for k in KS) + " |",
             "|---|" + "---|" * len(KS)]
    for (query, floor), text in label.items():
        lines.append(f"| {text} | " + " | ".join(
            f"{counts[(query, k, floor)]}/{n}" for k in KS) + " |")
    lines += ["", f"Trials with tied chunk scores: execution {ties['execution']}/{n}, "
                  f"recall {ties['recall']}/{n}"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", default="trials.jsonl")
    args = p.parse_args()
    rows = [json.loads(line) for line in Path(args.trials).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    print(table(*coverage(rows)))


if __name__ == "__main__":
    main()
