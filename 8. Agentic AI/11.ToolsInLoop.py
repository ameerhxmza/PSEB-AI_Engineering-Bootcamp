from dotenv import load_dotenv
from openai import OpenAI
import os
import json

load_dotenv()

MODEL = "openai/gpt-oss-120b"

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)

# agent_example.py
# A simple AGENT: the LLM decides which tools to call, in a loop, until it can answer.
#   Step 1 -> write tools as normal Python functions
#   Step 2 -> describe them to the LLM (JSON schema)
#   Step 3 -> agent loop: LLM decides -> our code runs the tool -> result goes back
#   Step 4 -> stop when the LLM answers without asking for a tool (or after max_steps)
# Needs: pip install openai   and Ollama running with:  ollama pull llama3.2

# import json
# from openai import OpenAI

# # ---- Connect to the local LLM (Ollama) ----
# client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
# MODEL = "llama3.2"


# ============ Step 1: tools are just Python functions ============
FAKE_WEATHER = {"lahore": "18°C, smoggy", "karachi": "27°C, humid", "islamabad": "12°C, clear"}

def get_weather(city: str) -> str:
    return FAKE_WEATHER.get(city.lower(), f"No data for {city}")

def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:          # never eval() arbitrary text!
        return "Error: only numbers and + - * / ( ) are allowed"
    return str(eval(expression))


# ============ Step 2: describe the tools so the LLM knows they exist ============
def tool_schema(name, description, properties):
    """Build an OpenAI-style tool description with less typing."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),   # every parameter is required
            },
        },
    }

TOOLS = [
    tool_schema("get_weather", "Get the current weather for a city in Pakistan.",
                {"city": {"type": "string", "description": "City name, e.g. Lahore"}}),
    tool_schema("calculator", "Evaluate a basic arithmetic expression.",
                {"expression": {"type": "string", "description": "e.g. 125 * 4"}}),
]
FUNCTIONS = {"get_weather": get_weather, "calculator": calculator}


# ============ Step 3 + 4: the agent loop ============
def run_agent(task, max_steps=5):
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools when they help. "
                                      "When you have everything, give a short final answer."},
        {"role": "user", "content": task},
    ]

    for step in range(1, max_steps + 1):
        # DECIDE: the LLM looks at the conversation and the tool list
        response = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0
        )
        msg = response.choices[0].message
        messages.append(msg)                     # keep the LLM's turn in the history

        # No tool requested -> the LLM is giving its final answer
        if not msg.tool_calls:
            print(f"[step {step}] FINAL ANSWER: {msg.content}")
            return msg.content

        # ACT: our code runs every tool the LLM asked for
        for call in msg.tool_calls:
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
                result = FUNCTIONS[name](**args)
            except Exception as e:               # bad tool name or bad arguments
                result = f"ERROR: {e}"
            print(f"[step {step}] tool {name}({call.function.arguments}) -> {result}")

            # OBSERVE: send the result back so the LLM can use it
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})

    return "Stopped: reached max_steps without a final answer."


if __name__ == "__main__":
    print("What the LLM sees for one tool:")
    print(json.dumps(TOOLS[0], indent=2))

    print("\n--- Agent run ---")
    run_agent("What is the weather in Lahore, and what is 125 * 4?")