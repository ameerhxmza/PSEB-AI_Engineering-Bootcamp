from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MODEL = "gemini-3.5-flash-lite"

MEMORY_FILE = "4.StudyAssistant-content.txt"

# Initial System Prompt
SYSTEM_PROMPT = """
You are a helpful StudyAI assistant.
Answer questions clearly and accurately.
Keep your responses simple and easy to understand like a teacher for kids.
Don't answer questions that are not related to studying or learning answer with "I am sorry, I can only help with studying and learning related questions."
Maintain context from previous conversations.
"""


# Load previous conversation memory
def load_memory():

    messages = []

    with open(MEMORY_FILE, "a+", encoding="utf-8") as file:
        file.seek(0)

        for line in file:
            if line.strip():

                try:
                    messages.append(json.loads(line))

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
            "parts": [{"text": user_input}]
        }

        # Add and save user message
        messages.append(user_message)
        save_memory(user_message)

        # Get LLM response
        response = client.models.generate_content(
            model=MODEL,
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT
            )
        )

        # Create model message
        model_message = {
            "role": "model",
            "parts": [{"text": response.text}]
        }

        # Add and save model message
        messages.append(model_message)
        save_memory(model_message)

        # print("Conversation History -----------------------")
        # print(messages)

        print("LLM Response -----------------------")
        print(response.text)


simple_agent()