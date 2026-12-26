
import re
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

# Ask the local LLM
def ask_llm(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# Hide sensitive information
def hide(text):
    text = re.sub(r"\S+@\S+", "[EMAIL]", text)
    text = re.sub(r"sk-\w+", "[KEY]", text)
    return text


# Ask the LLM
question = """
Write a short example message containing this email:
ali@mail.com

Also include this API key:
sk-abc123
"""

answer = ask_llm(question)

# Hide sensitive information from the response
safe_answer = hide(answer)

print("Original response:")
print(answer)

print("\nRedacted response:")
print(safe_answer)