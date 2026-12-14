
"""
Grounded answer with structured output (Pydantic) + citation check
==================================================================

USE_REAL_MODEL = True  -> asks Gemini API
USE_REAL_MODEL = False -> uses a scripted fake reply (no API call),
                          handy for testing the code path

Install:
pip install google-genai python-dotenv langchain-core pydantic
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError


# ==========================================
# 1. GEMINI CONNECTION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

USE_REAL_MODEL = True

model = "gemini-3.5-flash-lite"

NOT_FOUND = "I couldn't find this in the provided sources."


# --------------------------------------------------
# 2. OUTPUT SCHEMA
# --------------------------------------------------

class Citation(BaseModel):

    source_id: str = Field(
        description="Id of the source, e.g. S2"
    )

    quote: str = Field(
        description="Exact sentence or phrase copied word for word from that source"
    )


class GroundedAnswer(BaseModel):
    """An answer grounded in the provided sources."""

    answer: str = Field(
        description="The answer, with [id] citations after each fact"
    )

    citations: list[Citation] = Field(
        description="Every source used, with an exact supporting quote"
    )

    supported: bool = Field(
        description="False if the sources do not contain the answer"
    )


# --------------------------------------------------
# 3. SOURCES AND QUESTION
# --------------------------------------------------

DOCS = [
    {
        "id": "S1",
        "text": "Students who miss a final exam must submit a medical certificate "
                "within 5 working days. A make-up exam is then scheduled by the department."
    },

    {
        "id": "S2",
        "text": "Late assignment submissions lose 10% of the marks per day."
    },

    {
        "id": "S3",
        "text": "Students must keep at least 75% attendance to sit the final exam."
    },
]

question = "I submitted my assignment 2 days late. How many marks will I lose?"


def format_sources(docs):

    text = ""

    for doc in docs:

        text += f"[{doc['id']}] {doc['text']}\n\n"

    return text


# --------------------------------------------------
# 4. PROMPT
# --------------------------------------------------

grounded_prompt = ChatPromptTemplate.from_messages([

    ("system",

     "You are the school's handbook assistant.\n\n"

     "Rules:\n"
     "1. Answer ONLY using the provided sources.\n"
     "2. Put an [id] citation after every fact, e.g. [S2].\n"
     "3. For every source you use, add a citation with an EXACT quote copied word for word.\n"
     f'4. If the sources do not contain the answer, set supported to false, citations to an empty list, '
     f'and answer to "{NOT_FOUND}"\n'
     "5. Do not guess or invent facts. Keep the answer within 3 sentences.\n"

    ),

    ("human", "Sources:\n{sources}\n\nQuestion: {question}"),

])


# --------------------------------------------------
# 5. SCRIPTED REPLY
# --------------------------------------------------

SCRIPTED_REPLY = GroundedAnswer(

    answer="You lose 10% of the marks per day, so 20% if you are 2 days late [S2].",

    citations=[
        Citation(
            source_id="S2",
            quote="Late assignment submissions lose 10% of the marks per day."
        )
    ],

    supported=True,

)


# --------------------------------------------------
# 6. ASK GEMINI AND RETURN PYDANTIC OBJECT
# --------------------------------------------------

def grounded_answer(
    question: str,
    docs: list[dict]
) -> GroundedAnswer:

    messages = grounded_prompt.format_messages(

        sources=format_sources(docs),

        question=question

    )

    if USE_REAL_MODEL:

        # Extract system and user messages

        system_instruction = ""
        user_message = ""

        for msg in messages:

            if msg.type == "system":

                system_instruction = msg.content

            elif msg.type == "human":

                user_message = msg.content

        # Call Gemini with structured output

        response = client.models.generate_content(

            model=model,

            contents=user_message,

            config=types.GenerateContentConfig(

                system_instruction=system_instruction,

                temperature=0,

                response_mime_type="application/json",

                response_schema=GroundedAnswer,

            )

        )

        reply = response.text

        if not reply:
            raise ValueError("Gemini returned an empty response.")

        try:

            return GroundedAnswer.model_validate_json(reply)

        except ValidationError as e:

            raise ValueError(
                f"Model reply did not match the schema:\n{reply}\n\n{e}"
            )

    else:

        # Use scripted response without calling Gemini

        return SCRIPTED_REPLY


# --------------------------------------------------
# 7. CHECK CITATIONS IN PYTHON
# --------------------------------------------------

def check_citations(
    ans: GroundedAnswer,
    docs: list[dict]
) -> list[str]:

    """Return a list of problems. An empty list means every citation is real."""

    texts = {
        d["id"]: d["text"]
        for d in docs
    }

    problems = []

    if ans.supported and not ans.citations:

        problems.append(
            "Marked supported but has no citations."
        )

    if not ans.supported:

        if ans.citations:
            problems.append(
                "Marked unsupported but contains citations."
            )

        if ans.answer != NOT_FOUND:
            problems.append(
                "Marked unsupported but answer does not match NOT_FOUND."
            )

    for c in ans.citations:

        if c.source_id not in texts:

            problems.append(
                f"{c.source_id}: source does not exist."
            )

        elif c.quote.strip().lower() not in texts[c.source_id].lower():

            problems.append(
                f"{c.source_id}: quote not found in source -> {c.quote!r}"
            )

        if f"[{c.source_id}]" not in ans.answer:

            problems.append(
                f"{c.source_id}: cited in the list but not in the answer text."
            )

    return problems


# --------------------------------------------------
# 8. RUN
# --------------------------------------------------

ans = grounded_answer(question, DOCS)

print(ans.model_dump_json(indent=2))

problems = check_citations(ans, DOCS)

if problems:

    print("\nCitation check: FAIL")

    for p in problems:

        print(" -", p)

    print("\nFinal:", NOT_FOUND)

else:

    print("\nCitation check: PASS")

    print("\nFinal:", ans.answer)
