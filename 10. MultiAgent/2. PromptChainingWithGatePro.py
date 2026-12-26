### Solved Example 1.1 — Prompt chaining with a gate
# - **Step 1:** make an outline (here: deterministic for clarity).
# - **Step 2 (gate):** check the outline has 3 points. If not, stop early instead of wasting an LLM call.
# - **Step 3:** write the final text.


# 1. First, understand the problem
# Suppose you want to build an AI application that:
# 1. Takes a topic from the user.
# 2. Generates an outline.
# 3. Checks whether the outline is good.
# 4. Writes an article.
# 5. Returns the final article.

# You need three different capabilities:
# - Communicate with an LLM.
# - Manage the workflow.
# - Maintain information between workflow steps.


import re
from typing import TypedDict

from openai import OpenAI
from langgraph.graph import StateGraph, START, END


# # --------------------------------
# # 1. Connect to Ollama
# # --------------------------------

# client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama"
# )

# MODEL = "llama3.2"

from openai import OpenAI
from dotenv import load_dotenv
import json, os, csv, math
from datetime import datetime

load_dotenv()

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"

# --------------------------------
# 2. Define workflow state
# --------------------------------

class ChainState(TypedDict):
    topic: str
    outline: list[str]
    text: str
    status: str


# --------------------------------
# 3. Generate outline
# --------------------------------

def make_outline(state: ChainState):

    prompt = f"""
    Create exactly 3 outline points about {state['topic']}.

    Each point must contain exactly 3 words.

    Return them in this format:

    1. First Point Here
    2. Second Point Here
    3. Third Point Here

    Do not add any introduction or explanation.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content or ""

    print("\nRAW LLM RESPONSE:")
    print(answer)

    # Extract numbered points using Python's re library
    matches = re.findall(
        r"(?m)^\s*(\d+)[.)]\s*(.+?)\s*$",
        answer
    )

    # Check whether numbering is exactly 1, 2, 3
    numbers = [int(number) for number, point in matches]

    if numbers != [1, 2, 3]:
        return {"outline": []}

    # Remove basic Markdown formatting
    points = [
        re.sub(r"[*_`]", "", point).strip()
        for number, point in matches
    ]

    return {"outline": points}


# --------------------------------
# 4. Validate outline (Gate)
# --------------------------------

def gate(state: ChainState):

    outline = state["outline"]

    # Check number of points
    if len(outline) != 3:
        print("\nGate: REJECTED - Must have 3 points")
        return "reject"

    # Check number of words in each point
    for point in outline:

        if len(point.split()) != 3:
            print("\nGate: REJECTED - Each point must have 3 words")
            return "reject"

    print("\nGate: APPROVED")
    return "write"


# --------------------------------
# 5. Write final article
# --------------------------------

def write_content(state: ChainState):

    outline = "\n".join(state["outline"])

    prompt = f"""
    Write a short article about {state['topic']}.

    Follow this outline:
    {outline}

    Explain all three points.
    Keep the article to approximately 2 lines.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    article = response.choices[0].message.content or ""

    return {
        "text": article,
        "status": "written"
    }


# --------------------------------
# 6. Reject incomplete outline
# --------------------------------

def reject(state: ChainState):

    return {
        "status": "rejected at gate: outline validation failed"
    }


# --------------------------------
# 7. Build LangGraph
# --------------------------------

graph = StateGraph(ChainState)

graph.add_node("outline", make_outline)
graph.add_node("write", write_content)
graph.add_node("reject", reject)

graph.add_edge(START, "outline")

graph.add_conditional_edges(
    "outline",
    gate,
    {
        "write": "write",
        "reject": "reject"
    }
)

graph.add_edge("write", END)
graph.add_edge("reject", END)


# --------------------------------
# 8. Compile graph
# --------------------------------

app = graph.compile()


# --------------------------------
# 9. Execute workflow
# --------------------------------

result = app.invoke({
    "topic": "Tool Calling",
    "outline": [],
    "text": "",
    "status": ""
})


# --------------------------------
# 10. Display results
# --------------------------------

print("\nSTATUS:", result["status"])

print("\nOUTLINE:")
print(result["outline"])

print("\nFINAL ARTICLE:")
print(result["text"])


# --------------------------------
# 11. Display Mermaid diagram
# --------------------------------

print("\nWORKFLOW DIAGRAM:")
print(app.get_graph().draw_mermaid())