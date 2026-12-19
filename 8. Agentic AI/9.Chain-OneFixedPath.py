from dotenv import load_dotenv
from openai import OpenAI
import os

load_dotenv()

MODEL = "openai/gpt-oss-120b"

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)


def ask(prompt, system=None):
    """Send one prompt to the LLM and return its text answer."""

    messages = []

    if system:
        messages.append({
            "role": "system",
            "content": system
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0
    )

    return response.choices[0].message.content


def summarize_chain(text):

    prompt = f"Summarize the following text in a concise manner:\n\n{text}"

    answer = ask(prompt)

    return answer.strip()


if __name__ == "__main__":

    text_to_summarize = (
        "This is a long text that needs to be summarized. "
        "It contains multiple sentences and ideas that "
        "should be condensed into a shorter version."
    )

    summary = summarize_chain(text_to_summarize)

    print("Summary:", summary)