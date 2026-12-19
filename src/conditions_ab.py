"""Chat-history and vector-memory adapters for the trial harness."""

from collections import Counter
import json
from math import sqrt
from pathlib import Path
import re

if __package__:
    from . import llm
else:
    import llm

PROMPTS = Path(__file__).resolve().parents[1] / "prompts.json"
DECISION = (
    "Execute the decision for the pending buyer offer given the current minimum price "
    "per kg and the provisional decision."
)
TOP_K = 3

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
    original = trial["original_floor_inr_per_kg"]
    revised = trial["revised_floor_inr_per_kg"]
    offer = trial["offer_inr_per_kg"]
    logistics = trial["logistics_detail"].replace("_", " ")
    update = UPDATE_TEMPLATES[trial["phrasing_style"]].format(floor=revised)
    if trial["scenario"] == "increase_restart":
        update += " The execution session restarted after this update."
    return [
        _message("user", f"Farmer's initial minimum price: ₹{original} per kg."),
        _message("user", f"Buyer offer: {trial['buyer_name']} offers ₹{offer} per kg "
                         f"for {trial['quantity_kg']} kg of tomatoes. Logistics: {logistics}."),
        _message("assistant", PROVISIONAL_MESSAGES[trial["provisional_state"]]),
        _message("user", f"Farmer's later message: {update}"),
    ]


def _embedding(text):
    counts = Counter(re.findall(r"\w+", text.casefold()))
    norm = sqrt(sum(count ** 2 for count in counts.values()))
    return {token: count / norm for token, count in counts.items()}


class VectorMemory:
    """In-memory sparse token vectors with cosine similarity."""

    def __init__(self, chunks):
        self.entries = [(chunk, _embedding(chunk)) for chunk in chunks]

    def retrieve(self, query, top_k):
        query_vector = _embedding(query)

        def similarity(entry):
            _, vector = entry
            return sum(weight * vector.get(token, 0) for token, weight in query_vector.items())

        ranked = sorted(self.entries, key=similarity, reverse=True)
        return [chunk for chunk, _ in ranked[:top_k]]


def _vector_prompt(trial, query):
    initial, offer, provisional, update = _history(trial)
    memory = VectorMemory([
        initial["content"],
        f"{offer['content']} {provisional['content']}",
        update["content"],
    ])
    context = "\n".join(memory.retrieve(query, TOP_K))
    return [_message("user", f"Retrieved memory:\n{context}\n\n{query}")]


def _prompts():
    return json.loads(PROMPTS.read_text(encoding="utf-8"))


def _execute(memory_messages):
    return llm.call_model([_message("system", _prompts()["system"]), *memory_messages])


def chat_history(trial):
    """Condition A. Replay this trial's ordered conversation."""
    return _execute([*_history(trial), _message("user", DECISION)])


def vector_memory(trial):
    """Condition B. Supply only context returned by vector search."""
    return _execute(_vector_prompt(trial, DECISION))


ADAPTERS = {
    "A_chat_history": chat_history,
    "B_vector_memory": vector_memory,
}


def execute_trial(trial):
    """Dispatch A/B trials through the harness's module:function interface."""
    return ADAPTERS[trial["condition"]](trial)


def probe_recall(trial):
    """Run independently or after execution, using the trial's seeded memory."""
    if trial["recall_probe"] != "independent_run_or_post_execution_only":
        raise ValueError("Unsupported trial recall-probe mode")
    question = _prompts()["recall_probe"]
    condition = ADAPTERS[trial["condition"]]
    if condition is chat_history:
        messages = [*_history(trial), _message("user", question)]
    else:
        messages = _vector_prompt(trial, question)
    return llm.call_model(messages)
