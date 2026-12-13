"""Graded tests. Run with:  pytest -q   (no API key needed)."""
import json
from pathlib import Path

import pytest

from llm import ScriptedLLM
from rag_agent import (Retriever, build_chunks, build_prompt, calculator, chunk_text,
                       hit_rate, load_documents, parse_action, run_agent)

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def retriever():
    return Retriever(build_chunks(load_documents(HERE / "docs")))


# ---- Part A ----
def test_load_documents_reads_all_six():
    docs = load_documents(HERE / "docs")
    assert [d["source"] for d in docs] == sorted(d["source"] for d in docs)
    assert len(docs) == 6 and all(d["text"].strip() for d in docs)


def test_chunk_sizes_and_overlap():
    text = " ".join(f"w{i}" for i in range(100))
    chunks = chunk_text(text, chunk_size=40, overlap=10)
    assert all(len(c.split()) <= 40 for c in chunks)
    assert chunks[0].split()[-10:] == chunks[1].split()[:10]   # neighbours share 10 words
    assert chunks[-1].split()[-1] == "w99"                      # nothing is lost at the end


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", chunk_size=5, overlap=5)


def test_build_chunks_keeps_source():
    chunks = build_chunks(load_documents(HERE / "docs"))
    assert {"source", "chunk_id", "text"} <= set(chunks[0])


# ---- Part B ----
def test_search_returns_k_sorted(retriever):
    results = retriever.search("excess baggage fee per kilogram", k=3)
    assert len(results) == 3
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_finds_right_document(retriever):
    assert retriever.search("online check-in opens", k=1)[0]["source"] == "checkin.md"
    assert retriever.search("Ravi Miles Gold status", k=1)[0]["source"] == "loyalty.md"


# ---- Part C ----
def test_prompt_is_grounded(retriever):
    results = retriever.search("refund", k=2)
    prompt = build_prompt("Can I get a refund?", results)
    assert "Can I get a refund?" in prompt
    assert all(r["source"] in prompt for r in results)   # sources shown for citation
    assert "I don't know" in prompt                       # refusal rule is present


# ---- Part D ----
def test_calculator():
    assert calculator("5 * 1500") == "7500"
    assert calculator("(28 - 23) * 1,500") == "7500"
    with pytest.raises(ValueError):
        calculator("__import__('os')")


def test_parse_action_handles_code_fences():
    reply = 'Sure!\n```json\n{"tool": "search", "input": "pets"}\n```'
    assert parse_action(reply) == {"tool": "search", "input": "pets"}
    with pytest.raises(ValueError):
        parse_action('{"tool": "delete_files", "input": "x"}')


def test_agent_searches_then_calculates(retriever):
    llm = ScriptedLLM([
        '{"tool": "search", "input": "excess baggage charge per kg"}',
        '{"tool": "calculator", "input": "(28 - 23) * 1500"}',
        '{"tool": "final_answer", "input": "You will pay PKR 7,500 [baggage.md]."}',
    ])
    result = run_agent("My Economy bag weighs 28 kg. How much extra?", retriever, llm)
    assert result["answer"] == "You will pay PKR 7,500 [baggage.md]."
    assert [s["tool"] for s in result["steps"]] == ["search", "calculator"]
    assert "1,500" in result["steps"][0]["observation"]       # search really ran
    assert result["steps"][1]["observation"] == "7500"        # calculator really ran
    assert "7500" in llm.prompts[2]                           # LLM saw earlier observations


def test_agent_recovers_from_bad_output(retriever):
    llm = ScriptedLLM(["I think the answer is 5", '{"tool": "final_answer", "input": "done"}'])
    result = run_agent("hi", retriever, llm)
    assert result["answer"] == "done"
    assert result["steps"][0]["tool"] == "error"


def test_agent_stops_at_max_steps(retriever):
    llm = ScriptedLLM(['{"tool": "search", "input": "pets"}'] * 10)
    result = run_agent("loop forever", retriever, llm, max_steps=3)
    assert len(result["steps"]) == 3
    assert "step limit" in result["answer"]


# ---- Part E ----
def test_hit_rate_on_eval_set(retriever):
    eval_set = json.loads((HERE / "eval_set.json").read_text())
    assert hit_rate(retriever, eval_set, k=3) >= 0.8
