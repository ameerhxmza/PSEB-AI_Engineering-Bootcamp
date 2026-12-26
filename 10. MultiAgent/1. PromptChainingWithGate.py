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


from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from openai import OpenAI
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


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
# 2. Define State
# --------------------------------

class ChainState(TypedDict):
    topic: str
    outline: list
    text: str
    status: str


# --------------------------------
# 3. Generate Outline using LLM
# --------------------------------

def make_outline(s):

    prompt = f"""
    Create exactly 4 outline points for an article about:
    {s['topic']}

  
    Do not write the article.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    points = [
        line.strip()
        for line in response.choices[0].message.content.split("\n")
        if line.strip()
    ]

    return {"outline": points}


# --------------------------------
# 4. Validate Outline
# --------------------------------

def gate(s):

    return "write" if len(s["outline"]) == 3 else "reject"


# --------------------------------
# 5. Write Final Article using LLM
# --------------------------------

def write_content(s):

    outline = "\n".join(s["outline"])

    prompt = f"""
    Write an article about {s['topic']}.

    Follow this outline:

    {outline}

    Explain each point clearly. And article should be only of 2 lines.
    """

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return {
        "text": response.choices[0].message.content,
        "status": "written"
    }


# --------------------------------
# 6. Reject Incomplete Outline
# --------------------------------

def reject(s):

    return {
        "status": "rejected at gate: outline incomplete"
    }


# --------------------------------
# 7. Build Graph
# --------------------------------

g = StateGraph(ChainState)

g.add_node("outline", make_outline)
g.add_node("write", write_content)
g.add_node("reject", reject)

g.add_edge(START, "outline")

g.add_conditional_edges(
    "outline",
    gate,
    {
        "write": "write",
        "reject": "reject"
    }
)

g.add_edge("write", END)
g.add_edge("reject", END)

chain_app = g.compile()

# print(g.get_graph().draw_mermaid())

# --------------------------------
# 8. Execute
# --------------------------------

result = chain_app.invoke({
    "topic": "Tool Calling",
    "outline": [],
    "text": "",
    "status": ""
})

print("\nSTATUS:", result["status"])

print("\nOUTLINE:")
for point in result["outline"]:
    print(point)

print("\nFINAL ARTICLE:")
print(result["text"])