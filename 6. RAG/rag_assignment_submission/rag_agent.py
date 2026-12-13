"""Mini Agentic RAG Assistant for Ravi Skyways.

Run the tests with:  pytest -q
"""
import ast
import json
import operator
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

VALID_TOOLS = {"search", "calculator", "final_answer"}


# ---------------- Part A: load and chunk ----------------

def load_documents(folder):
    """Read every .md file in `folder` -> list of {"source", "text"}, sorted by file name."""
    folder_path = Path(folder)
    docs = []
    for path in sorted(folder_path.glob("*.md"), key=lambda p: p.name):
        docs.append({
            "source": path.name,
            "text": path.read_text(encoding="utf-8"),
        })
    return docs


def chunk_text(text, chunk_size=60, overlap=15):
    """Split text into chunks of `chunk_size` words; neighbours share `overlap` words."""
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        # step = chunk_size - overlap would be <= 0, causing an infinite loop.
        raise ValueError(f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        # Stop once the final word has been included so we do not emit redundant tail chunks.
        if end == len(words):
            break
    return chunks


def build_chunks(docs, chunk_size=60, overlap=15):
    """Chunk every document and keep track of where each chunk came from."""
    all_chunks = []
    for doc in docs:
        pieces = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_id, piece in enumerate(pieces):
            all_chunks.append({
                "source": doc["source"],
                "chunk_id": chunk_id,
                "text": piece,
            })
    return all_chunks


# ---------------- Part B: retrieval ----------------

class Retriever:
    """TF-IDF retriever: turns chunks and queries into vectors, ranks by cosine similarity."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        # Fit once on the corpus so every query is projected into the same vocabulary space.
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in self.chunks])

    def search(self, query, k=3):
        if not self.chunks or k <= 0:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix).ravel()
        # argsort() orders ascending, so reverse it and take the top k indices.
        top_indices = scores.argsort()[::-1][:k]
        return [
            {**self.chunks[idx], "score": float(scores[idx])}
            for idx in top_indices
        ]


# ---------------- Part C: grounded answer ----------------

def build_prompt(question, results):
    """Prompt that forces the LLM to answer only from the retrieved context, with citations."""
    context_blocks = [f"[{r['source']}] {r['text']}" for r in results]
    context = "\n\n".join(context_blocks)
    return (
        "You are the Ravi Skyways customer support assistant.\n"
        "Answer the customer's question using ONLY the policy context below.\n"
        "Cite the source file name in brackets (for example, [baggage.md]) for every fact you state.\n"
        "If the context does not contain the answer, reply: I don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def answer_question(question, retriever, llm, k=3):
    """Classic RAG: retrieve -> build prompt -> generate."""
    results = retriever.search(question, k=k)
    prompt = build_prompt(question, results)
    return llm(prompt)


# ---------------- Part D: the agent ----------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.USub: operator.neg}


def calculator(expression):
    """Safely evaluate + - * / and brackets on numbers. Never uses eval()."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression: {expression!r}")

    try:
        result = walk(ast.parse(expression.replace(",", ""), mode="eval").body)
    except (SyntaxError, ZeroDivisionError) as err:
        raise ValueError(f"bad expression: {expression!r}") from err
    return str(int(result)) if float(result).is_integer() else str(round(result, 2))


AGENT_INSTRUCTIONS = """You are the Ravi Skyways assistant. You can use tools.
Reply with ONE JSON object and nothing else, in this form:
{"tool": "<search | calculator | final_answer>", "input": "<text>"}

Tools:
- search: look up airline policy. input = a short search query.
- calculator: do arithmetic. input = an expression like 5 * 1500.
- final_answer: give the answer to the customer. input = your answer, citing sources.

Rules: search before stating any policy fact. Use the calculator for any arithmetic.
"""


def parse_action(text):
    """Pull the JSON action out of the LLM reply (it may wrap it in ```json fences)."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in reply: {text!r}")

    try:
        action = json.loads(match.group(0))
    except json.JSONDecodeError as err:
        raise ValueError(f"invalid JSON in reply: {err}") from err

    if not isinstance(action, dict):
        raise ValueError("parsed JSON must be an object")
    tool = action.get("tool")
    if tool not in VALID_TOOLS:
        raise ValueError(f"unknown tool {tool!r}; expected one of {sorted(VALID_TOOLS)}")
    if "input" not in action:
        raise ValueError("missing required 'input' field")

    return {"tool": tool, "input": action["input"]}


def run_agent(question, retriever, llm, max_steps=5, k=3):
    """Think -> act -> observe loop. Returns {"answer": str, "steps": list of dicts}."""
    steps = []
    history = []

    for _ in range(max_steps):
        prompt_parts = [AGENT_INSTRUCTIONS, f"Question: {question}"]
        if history:
            prompt_parts.append("\n".join(history))
        prompt = "\n\n".join(prompt_parts)

        raw_reply = llm(prompt)
        try:
            action = parse_action(raw_reply)
        except ValueError as err:
            observation = (
                f"Error parsing your reply ({err}). "
                'Reply with ONE valid JSON object: {"tool": "<search | calculator | final_answer>", "input": "<text>"}'
            )
            steps.append({"tool": "error", "input": raw_reply, "observation": observation})
            history.append(f"Action: {raw_reply}\nObservation: {observation}")
            continue

        tool = action["tool"]
        tool_input = str(action["input"])

        if tool == "final_answer":
            return {"answer": tool_input, "steps": steps}

        if tool == "search":
            results = retriever.search(tool_input, k=k)
            observation = "\n\n".join(f"[{r['source']}] {r['text']}" for r in results)
        else:
            try:
                observation = calculator(tool_input)
            except ValueError as err:
                observation = f"Calculator error: {err}"

        steps.append({"tool": tool, "input": action["input"], "observation": observation})
        history.append(f"Action: {json.dumps(action)}\nObservation: {observation}")

    return {
        "answer": f"Could not complete the answer within the step limit ({max_steps} steps).",
        "steps": steps,
    }


# ---------------- Part E: evaluation ----------------

def hit_rate(retriever, eval_set, k=3):
    """Share of questions whose expected source appears in the top-k results."""
    if not eval_set:
        return 0.0
    hits = 0
    for item in eval_set:
        results = retriever.search(item["question"], k=k)
        retrieved_sources = {r["source"] for r in results}
        if item["source"] in retrieved_sources:
            hits += 1
    return hits / len(eval_set)
