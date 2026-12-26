# Here is the complete beginner-friendly example of Agent Tool Access Control using Python, Ollama, and LangGraph.

# The example has three agents:
# - Researcher
# - Accountant
# - Mailer
# Each agent has permission to use only specific tools.'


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


# 3. Define available tools

def search_notes(query):
    return f"Found notes about: {query}"


def calculator(a, b):
    return a + b


def lookup_fee(course):
    fees = {
        "python": 8000,
        "agentic ai": 15000
    }

    return fees.get(course.lower(), 0)


def send_email(message):
    return f"Email sent: {message}"


# 4. Define agent permissions

ALLOWLIST = {
    "researcher": ["search_notes"],
    "accountant": ["calculator", "lookup_fee"],
    "mailer": ["send_email"]
}


# 5. Register tools

TOOLS = {
    "search_notes": search_notes,
    "calculator": calculator,
    "lookup_fee": lookup_fee,
    "send_email": send_email
}


# 6. Check agent permissions

def enforce(agent, tool_name):

    allowed_tools = ALLOWLIST.get(agent, [])

    if tool_name not in allowed_tools:
        return False

    return True


# 7. Agent state

class AgentState(TypedDict):
    agent: str
    task: str
    tool: str
    result: str


# 8. Agent selects a tool

def select_tool(state):

    prompt = f"""
    You are a {state['agent']} agent.

    Your task is:
    {state['task']}

    Available tools:
    {list(TOOLS.keys())}

    Select the most suitable tool.

    Return ONLY the tool name.
    """

    tool = ask(prompt).strip()

    return {"tool": tool}


# 9. Execute tool with permission checking

def execute_tool(state):

    agent = state["agent"]
    tool = state["tool"]

    print("\nAgent:", agent)
    print("Selected tool:", tool)

    # Check permission before execution
    if not enforce(agent, tool):

        message = f"ACCESS DENIED: {agent} cannot use {tool}"

        print(message)

        return {"result": message}

    # Execute permitted tool
    if tool == "search_notes":
        result = TOOLS[tool](state["task"])

    elif tool == "calculator":
        result = TOOLS[tool](10, 20)

    elif tool == "lookup_fee":
        result = TOOLS[tool]("agentic ai")

    elif tool == "send_email":
        result = TOOLS[tool]("Your task is completed")

    else:
        result = "Unknown tool"

    print("Tool result:", result)

    return {"result": str(result)}


# 10. Build LangGraph

graph = StateGraph(AgentState)

graph.add_node("select_tool", select_tool)
graph.add_node("execute_tool", execute_tool)

graph.add_edge(START, "select_tool")
graph.add_edge("select_tool", "execute_tool")
graph.add_edge("execute_tool", END)

app = graph.compile()


# 11. Test different agents

tests = [
    {
        "agent": "researcher",
        "task": "Search company notes"
    },
    {
        "agent": "researcher",
        "task": "Send an email"
    },
    {
        "agent": "accountant",
        "task": "Calculate two numbers"
    },
    {
        "agent": "intern",
        "task": "Calculate two numbers"
    }
]


# 12. Run agents

for test in tests:

    print("\n==========================")

    result = app.invoke({
        "agent": test["agent"],
        "task": test["task"],
        "tool": "",
        "result": ""
    })

    print("Final result:", result["result"])