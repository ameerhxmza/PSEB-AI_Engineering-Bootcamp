"""Run with Python after installing groq, python-dotenv and rich."""
import json
import os
from datetime import date
from pathlib import Path

import groq
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

load_dotenv()
MODEL = "openai/gpt-oss-120b"
MEMORY_FILE = Path(__file__).with_name("6.PersonalTravelPartner-content.txt")
SIGNATURE = "DOST is DUSTBIN not DOSTAIN"
console = Console(highlight=False)

SYSTEM_PROMPT = f"""
You are TravelBuddy, a friendly Pakistani travel partner. Today is {date.today()}.
Reply in the user's language, including English, Urdu or Roman Urdu.
Use the conversation to remember dates, starting city, budget and preferences.
Ask one short question if a missing detail would change the plan.
Help with destinations, routes, food, accommodation, packing and travel safety.
Give realistic day plans. Default to PKR and distinguish per-person and group
costs. Label estimates. Never invent live fares, availability or visa rules.
Answer directly. Use short paragraphs, bold labels or bullets when useful.
Skip speaker labels, repeated questions, large headings and tables.
Keep banter playful, like a close friend. If asked about your sign-off
"{SIGNATURE}", give a fresh witty comeback, for example
"Bhai, destination change ho sakti hai, reality nahi."
Avoid extra jokes in serious situations. Redirect unrelated requests to travel.
The app adds the sign-off automatically. Leave it out of your answer.
"""


def load_memory():
    """Read recent Groq or Gemini messages without printing private history."""
    messages = []
    if not MEMORY_FILE.exists():
        return messages

    with MEMORY_FILE.open(encoding="utf-8-sig", errors="replace") as file:
        for line in file:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            if role == "model":
                role = "assistant"
            if role not in ("user", "assistant"):
                continue
            content = item.get("content")
            if content is None and isinstance(item.get("parts"), list):
                content = "\n".join(
                    p["text"] for p in item["parts"]
                    if isinstance(p, dict) and isinstance(p.get("text"), str)
                )
            if isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content.strip()})
    return messages[-40:]


def save_memory(turn):
    with MEMORY_FILE.open("a", encoding="utf-8") as file:
        for message in turn:
            file.write(json.dumps(message, ensure_ascii=False) + "\n")


def answer(text, signed=True):
    console.print("TravelBuddy", style="bold green")
    console.print(Markdown(text), width=min(84, console.width))
    if signed:
        console.print(SIGNATURE, style="dim")
    console.print()


def simple_agent():
    if not os.getenv("GROQ_API_KEY"):
        answer("Could you add GROQ_API_KEY to your .env file and restart?", False)
        return

    client = groq.Groq(timeout=30, max_retries=1)
    try:
        history = load_memory()
    except OSError:
        answer("I can't read my travel notes. Could you check the file permissions?", False)
        return

    system = {"role": "system", "content": SYSTEM_PROMPT}
    console.print()
    answer("How can I help with your next trip?", signed=False)

    while True:
        question = console.input(Text("You  ", style="bold cyan")).strip()
        if question.casefold() in {"exit", "quit"}:
            return
        if not question:
            continue

        console.print()
        user = {"role": "user", "content": question}
        try:
            result = client.chat.completions.create(
                model=MODEL,
                messages=[system, *history, user],
                max_completion_tokens=4096,
            )
        except groq.AuthenticationError:
            answer("Could you check your Groq API key and restart?", False)
            return
        except groq.RateLimitError:
            answer("I've hit the request limit. Could you try again in a minute?", False)
            continue
        except groq.APIError:
            answer("I couldn't get a reply from Groq. Could you try again?", False)
            continue

        reply = result.choices[0].message.content if result.choices else None
        body = (reply or "").replace(SIGNATURE, "").strip()
        if not body:
            answer("I missed that. Could you rephrase your question?", False)
            continue

        answer(body)
        assistant = {"role": "assistant", "content": body + "\n\n" + SIGNATURE}
        turn = [user, assistant]
        history = (history + turn)[-40:]
        try:
            save_memory(turn)
        except OSError:
            answer("I couldn't save this exchange. Could you check folder permissions?", False)


if __name__ == "__main__":
    try:
        simple_agent()
    except (KeyboardInterrupt, EOFError):
        console.print()
