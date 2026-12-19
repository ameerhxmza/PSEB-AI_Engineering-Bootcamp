"""Run Part E locally. Save only complete transcripts and never log credentials."""
import os
from pathlib import Path

from dotenv import load_dotenv
from live_llm import gemini

from my_agent import LIVE_QUESTIONS, build_agent

ROOT = Path(__file__).resolve().parent


def main():
    load_dotenv(ROOT / ".env")
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set GOOGLE_API_KEY in .env before running Part E.")
    model_name = os.getenv("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    model = gemini(model_name)
    agent = build_agent(model)
    transcript = [f"Model: {model_name}"]
    print(transcript[0])
    for i, question in enumerate(LIVE_QUESTIONS, 1):
        try:
            messages = agent.invoke({"messages": [{"role": "user", "content": question}]})["messages"]
        except Exception as exc:
            raise SystemExit(
                f"Question {i} failed ({type(exc).__name__}). Check your key, model, "
                "connection and quota. No new transcript saved."
            ) from None
        if not messages[-1].text.strip():
            raise SystemExit(f"Empty reply to question {i}. No new transcript saved.")
        lines = ["=" * 70, f"Q{i}: {question}"]
        for msg in messages[1:]:
            for call in getattr(msg, "tool_calls", []) or []:
                lines.append(f"  -> call {call['name']}({call['args']})")
            if msg.type == "tool":
                lines.append("  <- " + msg.content.replace("\n", "\n     "))
            elif msg.text:
                lines.append("ANSWER: " + msg.text)
        block = "\n".join(lines)
        transcript.append(block)
        print("\n" + block)
    output = "\n\n".join(transcript) + "\n"
    (ROOT / "live_output.txt").write_text(output, encoding="utf-8")
    report = ROOT / "report.md"
    content = report.read_text(encoding="utf-8")
    marker = "<!-- INSERT LIVE RUN -->"
    if marker in content:
        report.write_text(content.replace(marker, "````text\n" + output + "````"), encoding="utf-8")


if __name__ == "__main__":
    main()
