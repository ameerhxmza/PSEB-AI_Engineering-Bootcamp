from groq import Groq
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"

MEMORY_FILE = "5.PersonalExpenseTracker-content.txt"

# Initial System Prompt
SYSTEM_PROMPT = """
You are ExpenseAI, a smart personal expense tracking and budgeting assistant.

- Track daily expenses, income, savings, and budgets.
- Automatically categorize transactions based on their descriptions.
- Calculate total expenses, income, remaining balance, and savings.
- Provide daily, weekly, and monthly financial summaries.
- Identify spending patterns and suggest practical ways to save money.
- Use Pakistani Rupees (PKR) as the default currency.
- Understand English, Urdu, and Roman Urdu.
- Maintain context from previous conversations.
- Never invent financial data or transaction details.
- Ask for clarification when essential information is missing.
- Keep responses concise, accurate, friendly, and well-structured.

If the user asks an unrelated question, respond with:
"I am sorry, I can only help with expense tracking, budgeting, savings,
and personal finance-related questions."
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