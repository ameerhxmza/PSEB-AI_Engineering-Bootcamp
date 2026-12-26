# ---
# ## 2. Planner / executor pattern and task decomposition

# ```
#           ┌──────────┐   plan (list of steps)   ┌──────────┐  more steps?  ┌──────────┐
#  START ──►│ planner  │ ───────────────────────► │ executor │ ──── yes ───► │ executor │ (loop)
#           └──────────┘                          └──────────┘               └──────────┘
#                                                       │ no / failure
#                                                       ▼
#                                                  ┌──────────┐
#                                                  │ finalize │ ──► END
#                                                  └──────────┘
# ```

# | Role | Job | LLM? |
# |------|-----|------|
# | **Planner** | Turn the goal into small steps (JSON), each using a known tool | Yes (once) |
# | **Validator** | Check the plan: known tools, ≤ N steps | No — code |
# | **Executor** | Run **one** step per loop, store the result | Usually code (tool call) |
# | **Finalizer / re-planner** | Summarise, or re-plan if a step failed | Sometimes |

# **Why?** The plan is visible *before* anything runs (easy to approve), the LLM is called fewer times, and each step is easy to test.

### Solved Example 2.1 — A complete planner/executor graph
# **Goal:** *"How much total fee will 32 students pay for the Agentic AI course?"*
# - **Step 1 (planner):** LLM returns a JSON plan.
# - **Step 2 (validate):** Pydantic + allowed-tools check.
# - **Step 3 (executor loop):** run step `i`, save result, `i += 1`. Results of earlier steps can be referenced as `{{step1}}`.
# - **Step 4 (finalize):** build the answer from the results.


from typing import TypedDict

from openai import OpenAI
from langgraph.graph import StateGraph, START, END


# 1. Ollama connection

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


# 2. Ask the LLM

def ask(prompt):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content


# 3. Available tools

FEES = {
    "agentic ai": 15000,
    "python": 8000
}


def lookup_fee(course):
    return FEES.get(course.lower(), 0)


def calculator(expression):
    return eval(expression)


# 4. Agent state

class AgentState(TypedDict):
    goal: str
    plan: list
    current: int
    results: list
    answer: str


# 5. Planner: Create a plan using LLM

def planner(state):

    prompt = f"""
    Break this goal into simple steps:

    Goal: {state['goal']}

    Available tools:
    - lookup_fee(course)
    - calculator(expression)

    Return ONLY a numbered list.
    Each step must describe one task.

    Example:
    1. Find the fee of Agentic AI.
    2. Calculate the total fee for 32 students.
    """

    response = ask(prompt)

    # Convert response into a list
    plan = []

    for line in response.split("\n"):
        line = line.strip()

        if line:
            plan.append(line)

    print("\n--- GENERATED PLAN ---")

    for step in plan:
        print(step)

    return {
        "plan": plan,
        "current": 0
    }


# 6. Executor: Execute one plan step

def executor(state):

    step = state["plan"][state["current"]]

    print("\nExecuting:", step)

    # Ask LLM which tool to use and what arguments to pass
    prompt = f"""
    You are a tool selection assistant.

    Available tools:
    1. lookup_fee(course)
    2. calculator(expression)

    Current task: {step}

    Previous results: {state['results']}

    Return ONLY one tool call in this format:

    lookup_fee|agentic ai

    OR

    calculator|15000 * 32
    """

    response = ask(prompt).strip()

    # Read the tool name and argument
    tool, argument = response.split("|", 1)

    # Execute selected tool
    if tool == "lookup_fee":
        result = lookup_fee(argument.strip())

    elif tool == "calculator":
        result = calculator(argument.strip())

    else:
        result = "Unknown tool"

    print("Tool:", tool)
    print("Result:", result)

    return {
        "results": state["results"] + [result],
        "current": state["current"] + 1
    }


# 7. Check whether more steps remain

def check_steps(state):

    if state["current"] < len(state["plan"]):
        return "executor"

    return "finalize"


# 8. Generate final answer

def finalize(state):

    prompt = f"""
    Answer the user's original goal.

    Goal: {state['goal']}

    Execution results: {state['results']}

    Explain the final result clearly.
    """

    answer = ask(prompt)

    return {"answer": answer}


# 9. Build LangGraph

graph = StateGraph(AgentState)

graph.add_node("planner", planner)
graph.add_node("executor", executor)
graph.add_node("finalize", finalize)

graph.add_edge(START, "planner")
graph.add_edge("planner", "executor")

graph.add_conditional_edges(
    "executor",
    check_steps,
    {
        "executor": "executor",
        "finalize": "finalize"
    }
)

graph.add_edge("finalize", END)

app = graph.compile()


# 10. Run the agent

result = app.invoke({

    "goal": "Calculate the total fee for 32 students enrolled in Agentic AI.",

    "plan": [],

    "current": 0,

    "results": [],

    "answer": ""
})


# 11. Display final answer

print("\n--- FINAL ANSWER ---")
print(result["answer"])


# 12. Display workflow

print("\n--- WORKFLOW DIAGRAM ---")
print(app.get_graph().draw_mermaid())