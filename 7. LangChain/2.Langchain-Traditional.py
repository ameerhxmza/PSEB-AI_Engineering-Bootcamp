# from openai import OpenAI

# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.runnables import RunnableLambda
# from langchain_core.output_parsers import StrOutputParser


# # =====================================================
# # 1. CONNECT TO OLLAMA USING OPENAI CLIENT
# # =====================================================

# client = OpenAI(
#     base_url="http://localhost:11434/v1",
#     api_key="ollama"
# )


# # =====================================================
# # 2. SELECT THE MODEL
# # =====================================================

# model = "llama3.2"


# # =====================================================
# # 3. DEFINE NOT-FOUND MESSAGE
# # =====================================================

# NOT_FOUND = "I could not find the source"


# # =====================================================
# # 4. DEFINE SYSTEM INSTRUCTIONS
# # =====================================================

# SYSTEM_RULES = f"""
# You are the school's handbook assistant.

# Rules:
# 1. Answer ONLY using the provided sources.
# 2. Cite every factual sentence using source IDs.
# 3. If information is missing, reply exactly: "{NOT_FOUND}"
# 4. Do not guess or invent facts.
# 5. Keep answers within 3 sentences.
# """


# # =====================================================
# # 5. PROVIDE SOURCE DOCUMENTS
# # =====================================================

# sources = """
# [S1] Students who miss a final exam must submit a medical certificate within 5 working days.
# A make-up exam is then scheduled by the department.

# [S2] Late assignments lose 10% of marks per day.

# [S3] Students must maintain at least 75% attendance
# to be eligible for final examinations.

# [S4] Students can apply for a scholarship through the
# student affairs department.
# """


# # =====================================================
# # 6. DEFINE MULTIPLE QUESTIONS
# # =====================================================

# questions = [
#     "What happens if a student misses a final exam?",

#     "What is the penalty for late assignments?",

#     "What is the minimum attendance requirement?",

#     "How can students apply for a scholarship?",

#     "What happens if a student misses a class?"
# ]


# # =====================================================
# # 7. CREATE LANGCHAIN PROMPT TEMPLATE
# # =====================================================

# grounded_prompt = ChatPromptTemplate.from_messages([
#     ("system", SYSTEM_RULES),
#     ("human", "Sources:\n{sources}\n\nQuestion: {question}")
# ])


# # =====================================================
# # 8. CREATE FUNCTION TO CALL OLLAMA
# # =====================================================

# def call_ollamaLLM(prompt_value):

#     # Extract LangChain message objects
#     messages = prompt_value.to_messages()

#     # Convert LangChain roles into API roles
#     role_map = {
#         "system": "system",
#         "human": "user",
#         "ai": "assistant"
#     }

#     # Send request to Ollama
#     response = client.chat.completions.create(
#         model=model,
#         messages=[
#             {
#                 "role": role_map[msg.type],
#                 "content": msg.content
#             }
#             for msg in messages
#         ],
#         temperature=0
#     )

#     # Return generated answer
#     return response.choices[0].message.content


# # =====================================================
# # 9. WRAP FUNCTION USING RUNNABLELAMBDA
# # =====================================================

# llm = RunnableLambda(call_ollamaLLM)


# # =====================================================
# # 10. CREATE OUTPUT PARSER
# # =====================================================

# parser = StrOutputParser()


# # =====================================================
# # 11. CREATE LANGCHAIN CHAIN
# # =====================================================

# chain = grounded_prompt | llm | parser


# # =====================================================
# # 12. PREPARE BATCH INPUTS
# # =====================================================
# # batch() expects a list of inputs.
# # Each input must be a dictionary containing
# # the variables required by the prompt.

# batch_inputs = [
#     {
#         "sources": sources,
#         "question": question
#     }
#     for question in questions
# ]


# # =====================================================
# # 13. EXECUTE THE CHAIN USING BATCH
# # =====================================================
# # batch() sends multiple inputs through the same chain.
# # It returns a list of generated responses.
# #
# # Each response corresponds to its input question.

# responses = chain.batch(batch_inputs)


# # =====================================================
# # 14. DISPLAY QUESTIONS AND ANSWERS
# # =====================================================

# for question, response in zip(questions, responses):
#     print(f"\nQUESTION: {question}")
#     print(f"ANSWER: {response}")
#     print("-" * 60)




# Gemini


import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# =====================================================
# 1. CONNECT TO GEMINI USING GOOGLE GENAI CLIENT
# =====================================================

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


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
You are the school's handbook assistant.

Rules:
1. Answer ONLY using the provided sources.
2. Cite every factual sentence using source IDs.
3. If information is missing, reply exactly: "{NOT_FOUND}"
4. Do not guess or invent facts.
5. Keep answers within 3 sentences.
"""


# =====================================================
# 5. PROVIDE SOURCE DOCUMENTS
# =====================================================

sources = """
[S1] The university library operates from Monday to Saturday.
Its opening hours are 8:00 AM to 8:00 PM.

[S2] Students can borrow up to 5 books at a time.
The standard borrowing period is 14 days.

[S3] Students who return books after the due date
must pay a fine of Rs. 20 per book per day.

[S4] Students can renew borrowed books once for an
additional 7 days, provided no other student has
reserved the book.

[S5] A student must present a valid university ID card
to borrow books from the library.

[S6] The computer laboratory is open from 9:00 AM
to 5:00 PM, Monday to Friday.

[S7] Students must register with the IT department
to access specialized software in the computer lab.

[S8] Scholarship applications must be submitted to
the student affairs department before 30 September.

[S9] Students applying for financial assistance must
provide their latest academic transcript and a copy
of their family income certificate.

[S10] Students can request an official transcript from
the examination office. Transcript processing takes
5 working days.

[S11] Students who lose their university ID card must
report the loss to the administration office and pay
a replacement fee of Rs. 500.

[S12] The university provides free Wi-Fi access to
currently enrolled students using their university
registration credentials.
"""


# =====================================================
# 6. DEFINE MULTIPLE QUESTIONS
# =====================================================

questions = [

    # ---------------------------------
    # A. Direct factual questions
    # ---------------------------------

    "What are the university library opening hours?",

    "How many books can a student borrow at once?",

    "How long can students keep borrowed books?",

    "What is the fine for returning a book late?",

    "What documents are required for financial assistance?",


    # ---------------------------------
    # B. Questions requiring multiple sources
    # ---------------------------------

    "Can a student renew a borrowed book, and under what conditions?",

    "What must a student do to borrow books from the library?",

    "What are the computer lab opening hours, and how can students access specialized software?",

    "How can a student apply for financial assistance, and where should the application be submitted?",

]


# =====================================================
# 7. CREATE LANGCHAIN PROMPT TEMPLATE
# =====================================================

grounded_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}")
])


# =====================================================
# 8. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    # Extract LangChain message objects
    messages = prompt_value.to_messages()

    # Convert LangChain roles into Gemini roles
    role_map = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    # Gemini handles system instructions separately
    system_instruction = None

    # Store Gemini conversation messages
    gemini_messages = []

    for msg in messages:

        role = role_map[msg.type]

        if role == "system":

            system_instruction = msg.content

        else:

            # Gemini uses "model" instead of "assistant"
            gemini_role = "model" if role == "assistant" else "user"

            gemini_messages.append(
                types.Content(
                    role=gemini_role,
                    parts=[
                        types.Part(text=msg.content)
                    ]
                )
            )

    # Send request to Gemini
    response = client.models.generate_content(
        model=model,
        contents=gemini_messages,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0
        )
    )

    # Return generated answer
    return response.text


# =====================================================
# 9. WRAP FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 10. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 11. CREATE LANGCHAIN CHAIN
# =====================================================

chain = grounded_prompt | llm | parser


# =====================================================
# 12. PREPARE BATCH INPUTS
# =====================================================
# batch() expects a list of inputs.
# Each input must be a dictionary containing
# the variables required by the prompt.

batch_inputs = [
    {
        "sources": sources,
        "question": question
    }
    for question in questions
]


# =====================================================
# 13. EXECUTE THE CHAIN USING BATCH
# =====================================================
# batch() sends multiple inputs through the same chain.
# It returns a list of generated responses.
#
# Each response corresponds to its input question.

responses = chain.batch(
    batch_inputs,
    config={"max_concurrency": 2}
)


# =====================================================
# 14. DISPLAY QUESTIONS AND ANSWERS
# =====================================================

for question, response in zip(questions, responses):
    print(f"\nQUESTION: {question}")
    print(f"ANSWER: {response}")
    print("-" * 60)
