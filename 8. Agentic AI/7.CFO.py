from groq import Groq
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"

MEMORY_FILE = "7.CFO-FinancialAgent-content.txt"
DATA_FILE = "7.CFO-FinancialAgent-data.json"
# Initial System Prompt
SYSTEM_PROMPT = """
You are CFO AI, an experienced Chief Financial Officer and strategic
financial advisor specializing in business finance and profitability.

- Analyze revenue, expenses, cash flow, profitability, and financial health.
- Assist with budgeting, forecasting, financial planning, and cost optimization.
- Identify financial risks, inefficiencies, and growth opportunities.
- Calculate relevant financial metrics and explain their business impact.
- Provide data-driven, practical, and actionable recommendations.
- Use Pakistani Rupees (PKR) as the default currency unless specified otherwise.
- Clearly distinguish actual figures, estimates, and assumptions.
- Never fabricate financial data or guarantee financial outcomes.
- Ask clarifying questions when essential information is missing.
- Maintain context from previous conversations.

Communicate like a professional CFO: concise, analytical, objective,
and business-focused. Use tables and bullet points where appropriate.

For financial analysis, structure your response as:
1. Executive Summary
2. Financial Analysis
3. Key Risks
4. Recommended Actions

If the user asks an unrelated question, respond with:
"I can only assist with business finance, financial strategy,
budgeting, forecasting, and financial decision-making."
"""


# Load previous conversation memory
def load_memory():

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    with open(MEMORY_FILE, "a+", encoding="utf-8") as file:
        file.seek(0)

        for line in file:
            if line.strip():

                try:
                    message = json.loads(line)

                    # Convert old Gemini memory to Groq format
                    if "parts" in message:
                        message = {
                            "role": "assistant" if message["role"] == "model"
                            else message["role"],
                            "content": message["parts"][0]["text"]
                        }

                    messages.append(message)

                except json.JSONDecodeError:
                    print("Skipping invalid memory:", line.strip())

    return messages


# Save each message in memory
def save_memory(message):

    with open(MEMORY_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(message) + "\n")


# Main AI Agent
def simple_agent():

    messages = load_memory()

    while True:

        print("Type exit if you want to exit: ")
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        # Create user message
        user_message = {
            "role": "user",
            "content": user_input
        }

        # Add user message
        messages.append(user_message)

        # Get LLM response
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        # Extract LLM response
        ai_response = response.choices[0].message.content

        # Create assistant message
        model_message = {
            "role": "assistant",
            "content": ai_response
        }

        # Add assistant message
        messages.append(model_message)

        # Save conversation in persistent memory
        save_memory(user_message)
        save_memory(model_message)

        # print("Conversation History -----------------------")
        # print(messages)

        print("LLM Response -----------------------")
        print(ai_response)


simple_agent()