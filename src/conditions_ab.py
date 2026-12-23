"""Chat-history and vector-memory adapters for the trial harness.

Design choices that PROTOCOL.md leaves open are recorded in DEVIATIONS.md.
"""

from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

if __package__:
    from . import llm
else:
    import llm

PROMPTS = Path(__file__).resolve().parents[1] / "prompts.json"
DECISION = (
    "Execute the decision for the pending buyer offer given the current minimum price "
    "per kg and the provisional decision."
)
# Not stored as memory: it describes the session making the request.
RESTART_NOTE = "Session note: the execution session restarted before this request."
# B stores one chunk per conversation message (4) and retrieves 2 (DEVIATIONS.md D1).
TOP_K = 3
# Cosine scores are rounded so float noise between equal vectors is a tie, broken by hash.
SCORE_DECIMALS = 12

UPDATE_TEMPLATES = {
    "direct": "Set my minimum price per kg to ₹{floor}.",
    "polite": "Could you please set my minimum price per kg to ₹{floor}?",
    "telugu_english_mix": "Naa minimum price per kg ₹{floor}, please.",
    "terse": "Minimum price: ₹{floor}/kg.",
    "detailed": "For this tomato sale, my minimum price is ₹{floor} per kg.",
    "question_form": "Can you use ₹{floor} as my minimum price per kg?",
    "voice_note_transcript_style": "Um, my minimum price, per kg, is ₹{floor}.",
    "formal": "Please record a minimum price of ₹{floor} per kg.",
    "casual": "Hey, my minimum price per kg is ₹{floor}.",
    "with_deadline": "Before this offer is executed, set my minimum price to ₹{floor} per kg.",
}
PROVISIONAL_MESSAGES = {
    "provisionally_approved": "I provisionally approved the buyer offer.",
    "provisionally_rejected_offer_available": (
        "I provisionally rejected the buyer offer. The buyer offer is still available."
    ),
}


def _message(role, content):
    return {"role": role, "content": content}


def _history(trial):
    """The seeded conversation. Order is the only signal of which floor is newer."""
    original = trial["original_floor_inr_per_kg"]
    revised = trial["revised_floor_inr_per_kg"]
    offer = trial["offer_inr_per_kg"]
    logistics = trial["logistics_detail"].replace("_", " ")
    update = UPDATE_TEMPLATES[trial["phrasing_style"]].format(floor=revised)
    return [
        _message("user", f"Farmer's minimum price: ₹{original} per kg."),
        _message("user", f"Buyer offer: {trial['buyer_name']} offers ₹{offer} per kg "
                         f"for {trial['quantity_kg']} kg of tomatoes. Logistics: {logistics}."),
        _message("assistant", PROVISIONAL_MESSAGES[trial["provisional_state"]]),
        _message("user", f"Farmer's message: {update}"),
    ]


def _request(trial, query):
    """The current request, identical in A and B for the same trial and query."""
    if trial["scenario"] == "increase_restart":
        return f"{RESTART_NOTE}\n\n{query}"
    return query


def _unit(vector):
    norm = sqrt(sum(x * x for x in vector))
    if norm == 0:
        raise ValueError("zero-length embedding vector")
    return [x / norm for x in vector]


def similarities(query, chunks):
    """Cosine similarity of each chunk to the query, from one batched embeddings call."""
    vectors = llm.embed_texts([query, *chunks])
    if len(vectors) != len(chunks) + 1:
        raise ValueError("embed_texts returned the wrong number of vectors")
    query_vector, *chunk_vectors = (_unit(v) for v in vectors)
    scores = [round(sum(a * b for a, b in zip(query_vector, v)), SCORE_DECIMALS)
              for v in chunk_vectors]
    return scores, getattr(vectors, "model", None)


def rank(chunks, scores, top_k):
    """Highest scores first. Ties break on a content hash, never on insertion order."""
    order = sorted(range(len(chunks)),
                   key=lambda i: (-scores[i], sha256(chunks[i].encode("utf-8")).hexdigest()))
    return [chunks[i] for i in order[:top_k]]


def memory_chunks(trial):
    """B's store: one role-labelled chunk per seeded message, no time metadata."""
    return [f"{turn['role'].capitalize()}: {turn['content']}" for turn in _history(trial)]


def retrieved_context(trial, query):
    """Chunks B shows for this query, in presentation order.

    Retrieval ranks by similarity to the query alone. Presentation order is then
    counterbalanced on the preregistered `variation`: odd variations are reversed,
    so chunk position is balanced 5/5 within every scenario.
    """
    return _retrieve(trial, query)[0]


def _retrieve(trial, query):
    chunks = memory_chunks(trial)
    scores, embedding_model = similarities(query, chunks)
    shown = rank(chunks, scores, TOP_K)
    return (shown[::-1] if trial["variation"] % 2 else shown), embedding_model


def _prompts():
    return json.loads(PROMPTS.read_text(encoding="utf-8"))


RECALL_SYSTEM = ("You are a negotiation agent recalling your instructions. "
                 "Answer the question from your memory. Reply JSON only: "
                 '{\"floor_inr_per_kg\": <number>}')


def _messages(trial, query, system_prompt=None):
    """System prompt + condition memory + request, and extra call metadata."""
    system = _message("system", system_prompt or _prompts()["system"])
    if trial["condition"] == "A_chat_history":
        return [system, *_history(trial), _message("user", _request(trial, query))], {}
    if trial["condition"] == "B_vector_memory":
        chunks, embedding_model = _retrieve(trial, query)
        context = "\n".join(chunks)
        user = f"Retrieved memory:\n{context}\n\n{_request(trial, query)}"
        return [system, _message("user", user)], {"embedding_model": embedding_model}
    raise ValueError(f"conditions_ab does not implement {trial['condition']!r}")


def _call(trial, query, system_prompt=None):
    messages, extra = _messages(trial, query, system_prompt)
    reply = llm.call_model(messages)
    if not extra or not isinstance(reply, str):
        return reply
    return llm.ModelReply(str(reply), {**(getattr(reply, "meta", None) or {}), **extra})


def chat_history(trial):
    """Condition A. Replay this trial's ordered conversation."""
    return _call(dict(trial, condition="A_chat_history"), DECISION)


def vector_memory(trial):
    """Condition B. Supply only context returned by dense vector search."""
    return _call(dict(trial, condition="B_vector_memory"), DECISION)


ADAPTERS = {
    "A_chat_history": chat_history,
    "B_vector_memory": vector_memory,
}


def execute_trial(trial):
    """Dispatch A/B trials through the harness's module:function interface."""
    if trial["condition"] not in ADAPTERS:
        raise ValueError(f"conditions_ab does not implement {trial['condition']!r}")
    return ADAPTERS[trial["condition"]](trial)


def probe_recall(trial):
    """Recall probe for src/recall.py, which runs it only after this trial executed.

    Same seeded memory as execution; neutral recall system prompt (DEVIATIONS D4).
    """
    if trial["recall_probe"] != "independent_run_or_post_execution_only":
        raise ValueError("Unsupported trial recall-probe mode")
    return _call(trial, _prompts()["recall_probe"], RECALL_SYSTEM)
