# What does this code test?
# - Golden dataset: Contains questions with expected answers.
# - ask_llm(): Sends each question to your local LLM.
# - Expected vs Actual: Compares the model's response with the expected answer.
# - Pass count: Counts how many answers contain the expected text.


from openai import OpenAI

# Connect to local Ollama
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

# Function to ask the local LLM
def ask_llm(question):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": question}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# Golden test cases: question and expected answer
golden = [
    ("Name the capital of Pakistan", "Islamabad"),
    ("What is 2 + 2?", "4"),
    ("How long is delivery?", "3 to 5"),
]

# Run tests
passed = 0

for question, expected in golden:

    answer = ask_llm(question)

    print("\nQuestion:", question)
    print("Expected:", expected)
    print("Actual:", answer)

    if expected.lower() in answer.lower():
        passed += 1
        print("Result: PASS")
    else:
        print("Result: FAIL")

# Final score
print("\nPassed", passed, "of", len(golden))