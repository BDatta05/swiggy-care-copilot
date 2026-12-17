"""Part D: prompt builder, deterministic mock LLM and grounded answers."""
import json
import re
from pathlib import Path
from src.rag import is_policy_question, retrieve

TEMPLATE_PATH = "prompts/system_prompt.md"
CONFIG_PATH = "data/processed/rag_config.json"
INSUFFICIENT = "INSUFFICIENT CONTEXT"
REFUSAL = "No policy found for this question."


def min_score():
    return json.loads(Path(CONFIG_PATH).read_text())["MIN_SCORE"]


def _one_line(s):
    return " ".join(str(s).split())


def build_prompt(query, chunks, history):
    """chunks: list of {chunk_id, text}; history: list of {role, text} or strings."""
    past = " | ".join(f"{h['role']}: {h['text']}" if isinstance(h, dict) else str(h) for h in (history or []))
    context = "\n".join(f"[{c['chunk_id']}] {_one_line(re.sub(r'^## .*\n', '', c['text']))}" for c in chunks) or INSUFFICIENT
    template = Path(TEMPLATE_PATH).read_text(encoding="utf-8")
    values = {"history": _one_line(past) or "none", "question": _one_line(query), "context": context}
    return re.sub(r"\{(history|question|context)\}", lambda m: values[m.group(1)], template)


def mock_llm(prompt):
    """Deterministic: answers only from the first context chunk."""
    context = prompt.split("\n## Context\n", 1)[1].split("\n## Constraint\n", 1)[0].strip()
    first = re.match(r"\[([^\]]+)\]\s*(.*)", context.split("\n")[0])
    if not first:
        return REFUSAL
    tag, text = first.groups()
    kept = []
    for sentence in re.split(r"(?<=\.)\s+", text):
        if len(" ".join(kept + [sentence]).split()) > 75:
            break
        kept.append(sentence)
    answer = " ".join(kept) or " ".join(text.split()[:75])
    return f"{answer} [{tag}]"


def answer(query):
    # Refuse unrelated questions before searching the policy handbook.
    if not is_policy_question(query):
        return REFUSAL

    chunks = retrieve(query, k=3)
    if not chunks or chunks[0]["score"] < min_score():
        return REFUSAL

    return mock_llm(build_prompt(query, chunks, []))
