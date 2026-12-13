# # ------------------------------------------------------------
# # EXAMPLE 1: Cafe timings
# # ------------------------------------------------------------
# print("\n--- Example 1: Cafe ---")

# sources = """
# [S1] The cafe opens at 9 AM and closes at 11 PM.
# [S2] A cup of tea costs PKR 150.
# """

# print(ask(sources, "When does the cafe open?"))


# # ------------------------------------------------------------
# # EXAMPLE 2: Library rules
# # ------------------------------------------------------------
# print("\n--- Example 2: Library ---")

# sources = """
# [S1] Students can borrow 3 books at a time.
# [S2] Books must be returned within 14 days.
# """

# print(ask(sources, "How many books can I borrow?"))


# # ------------------------------------------------------------
# # EXAMPLE 3: Answer NOT in the sources
# # The model should reply with the NOT_FOUND message.
# # ------------------------------------------------------------
# print("\n--- Example 3: Not found ---")

# sources = """
# [S1] The bus leaves at 7:30 AM.
# [S2] The bus fare is PKR 100.
# """

# print(ask(sources, "Does the bus have WiFi?"))


# # ------------------------------------------------------------
# # EXAMPLE 4: Ask several questions with a loop
# # ------------------------------------------------------------
# print("\n--- Example 4: Many questions ---")

# sources = """
# [S1] The gym opens at 6 AM.
# [S2] Monthly membership costs PKR 4,000.
# [S3] Towels are provided free of charge.
# """

# questions = [
#     "What time does the gym open?",
#     "How much is the membership?",
#     "Do I need to bring a towel?",
#     "Is there a swimming pool?",
# ]

# for q in questions:
#     print("Q:", q)
#     print("A:", ask(sources, q))
#     print()


# # ------------------------------------------------------------
# # EXAMPLE 5: Ask your own question
# # ------------------------------------------------------------
# print("\n--- Example 5: Your turn ---")

# sources = """
# [S1] Python was created by Guido van Rossum.
# [S2] Python was first released in 1991.
# """

# question = input("Ask a question about Python: ")
# print(ask(sources, question))


# # ------------------------------------------------------------
# # PRACTICE (easy)
# # ------------------------------------------------------------
# # 1. Example 1: ask "How much is a cup of tea?"
# # 2. Example 2: add [S3] "Late returns cost PKR 20 per day." and ask about it.
# # 3. Example 3: ask a question that IS in the sources. Does it answer now?
# # 4. Example 4: add one more question to the list.
# # 5. Write your own sources about your school, shop or city and ask 2 questions.


import os
import time
from dotenv import load_dotenv

from google import genai
from google.genai import types, errors

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# =====================================================
# 1. CONNECT TO GEMINI
# =====================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


# =====================================================
# 2. SELECT THE MODEL
# =====================================================

model = "gemini-3.5-flash-lite"


# =====================================================
# 3. DEFINE NOT-FOUND MESSAGE
# =====================================================

NOT_FOUND = "I could not find the source"


# =====================================================
# 4. DEFINE SYSTEM INSTRUCTIONS
# =====================================================

SYSTEM_RULES = f"""
You are a helpful assistant that answers questions
using only the provided source documents.

Rules:
1. Answer ONLY using the provided sources.
2. Cite every factual sentence using source IDs.
3. If information is missing, reply exactly: "{NOT_FOUND}"
4. Do not guess or invent facts.
5. Keep answers within 3 sentences.
6. For simple calculations, calculate using the
   information explicitly provided in the sources.
"""


# =====================================================
# 5. CREATE LANGCHAIN PROMPT TEMPLATE
# =====================================================

grounded_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}")
])


# =====================================================
# 6. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    # Extract LangChain message objects
    messages = prompt_value.to_messages()

    # Map LangChain message types
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    system_instruction = None
    gemini_messages = []

    # Convert LangChain messages into Gemini format
    for msg in messages:

        role = role_map[msg.type]

        if role == "system":

            system_instruction = msg.content

        else:

            # Gemini uses "model" instead of "assistant"
            gemini_role = (
                "model" if role == "assistant" else "user"
            )

            gemini_messages.append(
                types.Content(
                    role=gemini_role,
                    parts=[
                        types.Part(text=msg.content)
                    ]
                )
            )

    # -------------------------------------------------
    # Send request with basic rate-limit handling
    # -------------------------------------------------

    max_retries = 3

    for attempt in range(max_retries):

        try:

            response = client.models.generate_content(
                model=model,
                contents=gemini_messages,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0
                )
            )

            if not response.text:
                raise RuntimeError(
                    "Gemini returned an empty response."
                )

            # Space out subsequent API requests
            time.sleep(5)

            return response.text

        except errors.ClientError as e:

            # Retry only rate-limit errors
            if e.code == 429 and attempt < max_retries - 1:

                wait_time = 40 * (attempt + 1)

                print(
                    f"\nRate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise


# =====================================================
# 7. WRAP GEMINI FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 8. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 9. CREATE LANGCHAIN CHAIN
# =====================================================

chain = grounded_prompt | llm | parser


# =====================================================
# 10. CREATE REUSABLE ASK FUNCTION
# =====================================================
# This function accepts:
# 1. sources: Knowledge provided to the LLM.
# 2. question: User's question.
#
# It executes the complete LangChain chain
# and returns the generated answer.

def ask(sources, question):

    response = chain.invoke({
        "sources": sources,
        "question": question
    })

    return response


# =====================================================
# EXAMPLE 1: CAFE TIMINGS
# =====================================================

print("\n--- Example 1: Cafe ---")

sources = """
[S1] The cafe opens at 9 AM and closes at 11 PM.
[S2] A cup of tea costs PKR 150.
"""

print(ask(sources, "When does the cafe open?"))


# =====================================================
# EXAMPLE 2: LIBRARY RULES
# =====================================================

print("\n--- Example 2: Library ---")

sources = """
[S1] Students can borrow 3 books at a time.
[S2] Books must be returned within 14 days.
"""

print(ask(sources, "How many books can I borrow?"))


# =====================================================
# EXAMPLE 3: ANSWER NOT IN THE SOURCES
# =====================================================

print("\n--- Example 3: Not found ---")

sources = """
[S1] The bus leaves at 7:30 AM.
[S2] The bus fare is PKR 100.
"""

print(ask(sources, "Does the bus have WiFi?"))


# =====================================================
# EXAMPLE 4: ASK SEVERAL QUESTIONS WITH A LOOP
# =====================================================

print("\n--- Example 4: Many questions ---")

sources = """
[S1] The gym opens at 6 AM.
[S2] Monthly membership costs PKR 4,000.
[S3] Towels are provided free of charge.
"""

questions = [
    "What time does the gym open?",
    "How much is the membership?",
    "Do I need to bring a towel?",
    "Is there a swimming pool?"
]

for q in questions:

    print("Q:", q)
    print("A:", ask(sources, q))
    print()


# =====================================================
# EXAMPLE 5: ASK YOUR OWN QUESTION
# =====================================================

print("\n--- Example 5: Your turn ---")

sources = """
[S1] Python was created by Guido van Rossum.
[S2] Python was first released in 1991.
"""

question = input("Ask a question about Python: ")

print(ask(sources, question))


# =====================================================
# PRACTICE 1: ASK ABOUT CAFE PRICE
# =====================================================

print("\n--- Practice 1: Cafe price ---")

sources = """
[S1] The cafe opens at 9 AM and closes at 11 PM.
[S2] A cup of tea costs PKR 150.
"""

print(ask(sources, "How much is a cup of tea?"))


# =====================================================
# PRACTICE 2: ADD A LATE RETURN RULE
# =====================================================

print("\n--- Practice 2: Library late fee ---")

sources = """
[S1] Students can borrow 3 books at a time.
[S2] Books must be returned within 14 days.
[S3] Late returns cost PKR 20 per day.
"""

print(
    ask(
        sources,
        "How much is the fine for returning a book late?"
    )
)


# =====================================================
# PRACTICE 3: ASK A QUESTION THAT IS IN THE SOURCES
# =====================================================

print("\n--- Practice 3: Bus fare ---")

sources = """
[S1] The bus leaves at 7:30 AM.
[S2] The bus fare is PKR 100.
"""

print(ask(sources, "How much is the bus fare?"))


# =====================================================
# PRACTICE 4: ADD ONE MORE GYM QUESTION
# =====================================================

print("\n--- Practice 4: Additional gym question ---")

sources = """
[S1] The gym opens at 6 AM.
[S2] Monthly membership costs PKR 4,000.
[S3] Towels are provided free of charge.
"""

questions = [
    "What time does the gym open?",
    "How much is the membership?",
    "Do I need to bring a towel?",
    "Is there a swimming pool?",
    "Are towels provided free of charge?"
]

for q in questions:

    print("Q:", q)
    print("A:", ask(sources, q))
    print()


# =====================================================
# PRACTICE 5: CREATE YOUR OWN SOURCES
# =====================================================

print("\n--- Practice 5: Your own sources ---")

# Sample bookstore information.
# These are fictional practice facts.

sources = """
[S1] The bookstore opens at 10 AM and closes at 9 PM.
[S2] Python programming books cost PKR 1,500.
[S3] Students receive a 10% discount on programming books.
[S4] The bookstore is closed on Sundays.
"""

questions = [
    "What time does the bookstore open?",
    "How much does a Python programming book cost?"
]

for q in questions:

    print("Q:", q)
    print("A:", ask(sources, q))
    print()


# =====================================================
# END OF ACTIVITY
# =====================================================

print("\n--- Activity Completed ---")

