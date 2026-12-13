"""LLM helpers. Any function that takes a prompt string and returns a string works as an `llm`."""
import os
import re
import time

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


class ScriptedLLM:
    """Fake LLM for testing: returns the given replies in order and records every prompt it saw."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def gemini_llm(prompt, model="gemini-3.5-flash-lite"):
    """Real LLM via the Gemini free tier. pip install google-genai; set GEMINI_API_KEY."""
    from google import genai
    from google.genai.errors import ClientError, ServerError

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for attempt in range(3):
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text
        except (ClientError, ServerError) as err:
            err_str = str(err)
            is_retryable = "429" in err_str or "503" in err_str
            if not is_retryable or attempt == 2:
                raise
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.IGNORECASE)
            wait_s = int(float(match.group(1))) + 2 if match else (40 if "429" in err_str else 5)
            print(f"[Gemini temporary limit/load ({'429' if '429' in err_str else '503'}) — waiting {wait_s}s to retry...]")
            time.sleep(wait_s)
