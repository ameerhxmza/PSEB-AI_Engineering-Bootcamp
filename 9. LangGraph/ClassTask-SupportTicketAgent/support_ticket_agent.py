"""QuickCart support ticket workflow built with LangGraph and Groq."""

from __future__ import annotations

import operator
import os
from urllib.parse import urlsplit, urlunsplit
from typing import Annotated, Literal, TypedDict

import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field


load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
QUALITY_BAR = 8
MAX_ATTEMPTS = 3
SPAM_WORDS = ("click here", "you won", "free iphone", "lottery", "crypto giveaway")

# ChatGroq adds `/openai/v1` when it creates the Groq client. If the env value
# already includes that API path, remove it here to avoid a duplicated URL.
configured_base_url = os.getenv("GROQ_API_BASE_URL", "https://api.groq.com")
base_parts = urlsplit(configured_base_url.rstrip("/"))
base_path = base_parts.path.rstrip("/")
if base_path.endswith("/openai/v1"):
    base_path = base_path[: -len("/openai/v1")]
GROQ_BASE_URL = urlunsplit((base_parts.scheme, base_parts.netloc, base_path, "", ""))

llm = ChatGroq(
    model=MODEL,
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
    base_url=GROQ_BASE_URL,
)


class TicketClassification(BaseModel):
    category: Literal["billing", "technical", "delivery", "refund", "general"]
    urgency: Literal["low", "medium", "high"]
    sentiment: Literal["calm", "frustrated", "angry"]


class ReplyReview(BaseModel):
    score: int = Field(ge=1, le=10, description="Reply quality from 1 (bad) to 10 (excellent)")
    feedback: str = Field(description="One or two sentences on how to improve the reply")


class TicketState(TypedDict, total=False):
    ticket_id: str
    customer_message: str
    category: str
    urgency: str
    sentiment: str
    draft_reply: str
    review_score: int
    review_feedback: str
    attempts: int
    status: str
    final_reply: str
    log: Annotated[list[str], operator.add]


classifier = llm.with_structured_output(TicketClassification)
reviewer = llm.with_structured_output(ReplyReview)


def spam_check(state: TicketState) -> dict:
    message = state.get("customer_message", "").strip().lower()
    if len(message) < 5 or any(word in message for word in SPAM_WORDS):
        return {"status": "auto_closed", "log": ["spam_check: closed as spam/empty"]}
    return {"status": "open", "log": ["spam_check: looks real"]}


def route_after_spam(state: TicketState) -> str:
    return "closed" if state.get("status") == "auto_closed" else "continue"


def classify(state: TicketState) -> dict:
    result = classifier.invoke(
        "Classify this QuickCart support ticket.\n" + state["customer_message"]
    )
    return {
        "category": result.category,
        "urgency": result.urgency,
        "sentiment": result.sentiment,
        "log": [f"classify: {result.category}/{result.urgency}/{result.sentiment}"],
    }


def route_after_classify(state: TicketState) -> str:
    if state.get("urgency") == "high" and state.get("sentiment") == "angry":
        return "escalate"
    return "draft"


def escalate(state: TicketState) -> dict:
    return {"status": "escalated", "log": ["escalate: sent to senior agent"]}


def draft_reply(state: TicketState) -> dict:
    attempts = state.get("attempts", 0) + 1
    prompt = (
        "You are a polite support agent for QuickCart, an online store in Pakistan.\n"
        f"Ticket category: {state['category']}. Customer tone: {state['sentiment']}.\n"
        "Write a short reply under 80 words. Do not promise refunds or dates you cannot confirm.\n\n"
        f"Customer message: {state['customer_message']}"
    )
    if state.get("review_feedback"):
        prompt += (
            f"\n\nPrevious draft:\n{state['draft_reply']}\n"
            f"Reviewer feedback: {state['review_feedback']}\nWrite an improved reply."
        )
    reply = llm.invoke(prompt).content
    if not isinstance(reply, str):
        reply = str(reply)
    return {"draft_reply": reply, "attempts": attempts, "log": [f"draft_reply: attempt {attempts}"]}


def review(state: TicketState) -> dict:
    result = reviewer.invoke(
        "You are a strict support team lead. Score the draft from 1 to 10 for accuracy, "
        "empathy, clarity, and policy safety. Give useful feedback. Do not reward promises "
        "that the company cannot verify.\n\n"
        f"Customer message: {state['customer_message']}\n\nDraft reply: {state['draft_reply']}"
    )
    return {
        "review_score": result.score,
        "review_feedback": result.feedback,
        "log": [f"review: score {result.score}"],
    }


def route_after_review(state: TicketState) -> str:
    if state.get("review_score", 0) >= QUALITY_BAR:
        return "good_enough"
    if state.get("attempts", 0) >= MAX_ATTEMPTS:
        return "out_of_attempts"
    return "try_again"


def human_approval(state: TicketState) -> dict:
    decision = interrupt(
        {
            "ticket_id": state["ticket_id"],
            "customer_message": state["customer_message"],
            "draft_reply": state["draft_reply"],
            "review_score": state.get("review_score"),
            "question": "Choose approve, edit, or reject.",
        }
    )
    action = str(decision.get("action", "reject")).strip().lower()
    if action == "approve":
        return {"final_reply": state["draft_reply"], "status": "approved", "log": ["human_approval: approved"]}
    if action == "edit":
        text = str(decision.get("text", "")).strip()
        if not text:
            return {"status": "rejected", "log": ["human_approval: empty edit rejected"]}
        return {"final_reply": text, "status": "approved", "log": ["human_approval: edited by human"]}
    return {"status": "rejected", "log": ["human_approval: rejected"]}


def route_after_human(state: TicketState) -> str:
    return "send" if state.get("status") == "approved" else "stop"


def send_reply(state: TicketState) -> dict:
    # Deliberately simulated: connect a real email/helpdesk API only after review.
    print(f"[SIMULATED EMAIL to customer {state['ticket_id']}] {state['final_reply']}")
    return {"status": "sent", "log": ["send_reply: sent (simulated)"]}


def build_graph(checkpointer=None):
    builder = StateGraph(TicketState)
    for name, node in (
        ("spam_check", spam_check),
        ("classify", classify),
        ("escalate", escalate),
        ("draft_reply", draft_reply),
        ("review", review),
        ("human_approval", human_approval),
        ("send_reply", send_reply),
    ):
        builder.add_node(name, node)
    builder.add_edge(START, "spam_check")
    builder.add_conditional_edges("spam_check", route_after_spam, {"closed": END, "continue": "classify"})
    builder.add_conditional_edges("classify", route_after_classify, {"escalate": "escalate", "draft": "draft_reply"})
    builder.add_edge("escalate", END)
    builder.add_edge("draft_reply", "review")
    builder.add_conditional_edges(
        "review",
        route_after_review,
        {"good_enough": "human_approval", "out_of_attempts": "human_approval", "try_again": "draft_reply"},
    )
    builder.add_conditional_edges("human_approval", route_after_human, {"send": "send_reply", "stop": END})
    builder.add_edge("send_reply", END)
    return builder.compile(checkpointer=checkpointer)


def run_ticket(graph, ticket_id: str, message: str) -> TicketState:
    config = {"configurable": {"thread_id": ticket_id}}
    result = graph.invoke(
        {"ticket_id": ticket_id, "customer_message": message, "attempts": 0, "log": []}, config
    )
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n=== HUMAN REVIEW: {ticket_id} ===")
        print("Customer:", payload["customer_message"])
        print("Draft:   ", payload["draft_reply"])
        print("Score:   ", payload["review_score"])
        action = input("approve / edit / reject: ").strip().lower()
        if action == "edit":
            decision = {"action": "edit", "text": input("Your reply: ").strip()}
        elif action == "approve":
            decision = {"action": "approve"}
        else:
            decision = {"action": "reject"}
        result = graph.invoke(Command(resume=decision), config)
    return result


def run_queue(tickets: list[tuple[str, str]]) -> list[TicketState]:
    """Run tickets with distinct threads and return their final states."""
    graph = build_graph(InMemorySaver())
    results = []
    for ticket_id, message in tickets:
        results.append(run_ticket(graph, ticket_id, message))
    return results


def results_dataframe(results: list[TicketState]) -> pd.DataFrame:
    """Build the activity's requested summary table from completed tickets."""
    columns = ["ticket_id", "category", "urgency", "sentiment", "attempts", "review_score", "status"]
    return pd.DataFrame([{key: result.get(key) for key in columns} for result in results], columns=columns)


if __name__ == "__main__":
    queue = [
        ("T1", "I was charged twice for order #4512. Please fix this."),
        ("T2", "My package says delivered but I never got it!!! I need it tomorrow."),
        ("T3", "CONGRATULATIONS you won a FREE iPhone, click here to claim now"),
        ("T4", "Hi, how do I change the email address on my account?"),
        ("T5", "The app crashes every time I open the cart on my Android phone."),
        ("T6", "I want a full refund NOW. Worst service ever, I am taking this to consumer court."),
        ("T7", " "),
        ("T8", "Do you deliver to Islamabad, and how many days does it take?"),
    ]
    results = run_queue(queue)
    report = results_dataframe(results)
    print("\n=== Queue summary ===")
    print(report.to_string(index=False))
    print("\nStatus counts:\n", report["status"].value_counts(dropna=False).to_string())
    print("Tickets closed before LLM:", report.loc[report["status"] == "auto_closed", "ticket_id"].tolist())
    drafted = report.loc[report["attempts"].notna(), "attempts"]
    print("Average drafting attempts:", round(float(drafted.mean()), 2) if not drafted.empty else "n/a")
