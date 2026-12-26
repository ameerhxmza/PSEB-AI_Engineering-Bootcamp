# ### Solved Example 1.3 — Map-reduce with `Send` (number of branches decided at run time)
# - **Step 1:** a router returns a **list of `Send("summarize", {...})`** — one per document.
# - **Step 2:** LangGraph runs `summarize` once per document (in parallel).
# - **Step 3:** results are appended via the reducer, then `combine` joins them.



from typing import TypedDict, Annotated
import operator

from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


# # Ollama connection
# client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama"
# )

# MODEL = "llama3.2"

# # Groq connection
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"


# Ask LLM
def ask(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


# Graph state
class State(TypedDict):
    docs: list
    summaries: Annotated[list, operator.add]
    final: str


# Send each document to summarize node
def split_docs(state):
    return [
        Send("summarize", {"doc": doc})
        for doc in state["docs"]
    ]


# Summarize one document
def summarize(state):
    result = ask(f"Summarize in one sentence: {state['doc']}")
    return {"summaries": [result]}


# Combine all summaries
def combine(state):
    return {"final": "\n".join(state["summaries"])}


# Build graph
graph = StateGraph(State)

graph.add_node("summarize", summarize)
graph.add_node("combine", combine)

graph.add_conditional_edges(START, split_docs, ["summarize"])
graph.add_edge("summarize", "combine")
graph.add_edge("combine", END)

app = graph.compile()


# Input
result = app.invoke({
    "docs": [
        "Python is a programming language.",
        "LangGraph helps build AI workflows.",
        "Ollama runs LLMs locally."
    ],
    "summaries": [],
    "final": ""
})


# Output
print(result["final"])