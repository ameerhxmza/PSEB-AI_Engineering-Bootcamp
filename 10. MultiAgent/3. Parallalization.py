# This example demonstrates Parallelization (Fan-out + Fan-in).

# We will perform three tasks simultaneously on the same customer review:
# 1. Sentiment analysis using the LLM.
# 2. Topic extraction using the LLM.
# 3. Word counting using normal Python.
# Finally, LangGraph combines all three results into one report.



from typing import TypedDict, Annotated
import operator

from openai import OpenAI
from langgraph.graph import StateGraph, START, END


# --------------------------------
# 1. Connect to Local Ollama
# --------------------------------

# client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama"
# )

# MODEL = "llama3.2"

# Groq connection
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"


# --------------------------------
# 2. Helper function to ask LLM
# --------------------------------

def ask(prompt):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# --------------------------------
# 3. Define State
# --------------------------------

class ReviewState(TypedDict):
    review: str
    results: Annotated[list, operator.add]
    report: str


# --------------------------------
# 4. Node 1: Sentiment Analysis
# --------------------------------

def sentiment(s):

    result = ask(
        f"What is the sentiment (positive/negative)? {s['review']}"
    )

    return {
        "results": [("sentiment", result)]
    }


# --------------------------------
# 5. Node 2: Extract Topics
# --------------------------------

def topics(s):

    result = ask(
        f"List the main topics in 3 words: {s['review']}"
    )

    return {
        "results": [("topics", result)]
    }


# --------------------------------
# 6. Node 3: Count Words
# --------------------------------

def length(s):

    word_count = len(s["review"].split())

    return {
        "results": [("words", word_count)]
    }


# --------------------------------
# 7. Node 4: Combine Results
# --------------------------------

def combine(s):

    report = ", ".join(
        f"{key}={value}"
        for key, value in sorted(s["results"])
    )

    return {
        "report": report
    }


# --------------------------------
# 8. Build LangGraph
# --------------------------------

graph = StateGraph(ReviewState)

# Register nodes
graph.add_node("sentiment", sentiment)
graph.add_node("topics", topics)
graph.add_node("length", length)
graph.add_node("combine", combine)


# --------------------------------
# 9. Create Parallel Paths
# --------------------------------

# Fan-out: Run three tasks from START
graph.add_edge(START, "sentiment")
graph.add_edge(START, "topics")
graph.add_edge(START, "length")


# Fan-in: Bring all results to combine
graph.add_edge("sentiment", "combine")
graph.add_edge("topics", "combine")
graph.add_edge("length", "combine")


# Connect combine to END
graph.add_edge("combine", END)


# --------------------------------
# 10. Compile Graph
# --------------------------------

app = graph.compile()


# --------------------------------
# 11. Execute Workflow
# --------------------------------

result = app.invoke({

    "review": "Delivery was late and the packaging was torn.",

    "results": [],

    "report": ""
})


# --------------------------------
# 12. Display Results
# --------------------------------

print("\nFINAL REPORT:")
print(result["report"])


# --------------------------------
# 13. Display Mermaid Diagram
# --------------------------------

print("\nWORKFLOW DIAGRAM:")
print(app.get_graph().draw_mermaid())