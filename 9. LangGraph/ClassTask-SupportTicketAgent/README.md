# QuickCart Support Ticket Agent

A complete LangGraph support ticket workflow based on the class activity. This version uses the Groq-compatible credentials already stored in the project `.env` file. It does not copy credentials into source files.

## Install

From the activated project virtual environment, run:

```powershell
pip install -r "9. LangGraph\ClassTask-SupportTicketAgent\requirements.txt"
```

The dependencies are `langgraph`, `langchain-groq`, `python-dotenv`, `pydantic`, and `pandas`.

The parent `.env` should provide `GROQ_API_KEY` and `GROQ_API_BASE_URL`. The default model is `openai/gpt-oss-20b`; override it by adding `GROQ_MODEL` to `.env` if your Groq account exposes a different available model. Groq model availability can vary by account. The supported model list is at [Groq's model docs](https://console.groq.com/docs/models).

## Run

From the repository root:

```powershell
python "9. LangGraph\ClassTask-SupportTicketAgent\support_ticket_agent.py"
```

Spam and empty tickets close before any LLM call. Angry, high urgency tickets are escalated. Other tickets are drafted, reviewed, and rewritten until the score reaches 8 or three drafts have been tried. The graph then pauses for `approve`, `edit`, or `reject`. Sending is simulated with a console message; no email or customer system is contacted.

## Graph flow

`START -> spam_check -> classify -> (escalate | draft_reply -> review -> [draft_reply loop | human_approval]) -> (send_reply | END)`

The in-memory checkpointer preserves paused tickets while this process is running. Restarting the process loses paused state; production use needs a persistent LangGraph checkpointer and appropriate data protection.
