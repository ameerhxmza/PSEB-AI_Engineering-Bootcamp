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
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0,          # 0 = more predictable answers
    )
    return response.choices[0].message.content


ROUTING = {   # Step 2 is pure Python: a lookup table WE wrote
    "billing":   {"team": "Accounts",   "tone": "apologetic and precise"},
    "technical": {"team": "IT Support", "tone": "clear, step-by-step"},
    "general":   {"team": "Front Desk", "tone": "friendly"},
}


def classify(ticket):
    """Step 1: ask the LLM for ONE category word, then clean its answer."""
    answer = ask(
        "Classify this ticket. Answer with ONE word only - billing, technical or general.\n"
        f"Ticket: {ticket}\nCategory:"
    ).lower()
    # Small models sometimes add extra words ("Category: Billing."),
    # so we look for any allowed word inside the answer.
    for category in ROUTING:
        if category in answer:
            return category
    return "general"            # safety net: unknown answer -> general


def support_workflow(ticket):
    print("\nTICKET:", ticket)

    # Step 1: LLM classifies (forced to pick from a fixed list)
    category = classify(ticket)
    print("Step 1 - category      :", category)

    # Step 2: deterministic routing (no LLM)
    route = ROUTING[category]
    print("Step 2 - routed to     :", route["team"])

    # Step 3: LLM writes the reply in the chosen tone
    reply = ask(
        f"Reply to the customer in a {route['tone']} tone. Max 2 sentences.\n"
        f"Ticket: {ticket}"
    ).strip()
    print("Step 3 - reply         :", reply)
    return reply


if __name__ == "__main__":
    while True:
        ticket = input("\nEnter a support ticket (or 'exit' to quit): ")
        if ticket.lower() == "exit":
            break
        support_workflow(ticket)
