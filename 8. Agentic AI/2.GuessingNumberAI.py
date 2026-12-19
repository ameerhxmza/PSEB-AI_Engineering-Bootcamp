import random
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

MEMORY_FILE = "1.FirstAgent-content.txt"

# Initial System Prompt
SYSTEM_PROMPT = """
You are a helpful AI assistant.
Answer questions clearly and accurately.
Keep your responses simple and easy to understand.
Maintain context from previous conversations.

Your task is to guess a secret number between 1 and 100.
Use previous guesses and feedback to improve your next guess.
Use the binary search strategy.
Return only an integer.
"""

# Load previous memory
if os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "r") as file:
        memory = file.read()
else:
    memory = ""

# Generate a random secret number
numbers = list(range(1, 101))
secret_number = random.choice(numbers)

low = 1
high = 100
attempts = 0

memory += "\n--- New Game ---\n"

# Agent loop
while True:

    prompt = f"""
    Previous memory:
    {memory}

    Current valid range: {low} to {high}.
    Guess the secret number.
    Return only an integer.
    """

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0
    )
)

    guess = int(response.text.strip())
    attempts += 1

    print(f"Gemini guessed: {guess}")

    if guess == secret_number:
        feedback = "Correct!"
    elif guess < secret_number:
        feedback = "Too low!"
        low = guess + 1
    else:
        feedback = "Too high!"
        high = guess - 1

    print(feedback)

    # Update memory
    memory += f"Guess: {guess}, Feedback: {feedback}\n"

    # Save memory to file
    with open(MEMORY_FILE, "w") as file:
        file.write(memory)

    if guess == secret_number:
        print(f"Total attempts: {attempts}")
        break