
# In your code, the chain is the sequence of steps that connects your
# prompt, source documents, question, and LLM (Gemini) to generate an answer.

# You are implementing a simple RAG (Retrieval-Augmented Generation) chain
# although your current code does not include a retrieval component.


# SYSTEM_RULES ─────────────┐
#                           |
# SOURCES ──────────────────┤
#                           ├──> format_messages()
# QUESTION ─────────────────┘
#                                   |
#                                   v
#                               role_map
#                                   |
#                                   v
#                            Gemini API Client
#                                   |
#                                   v
#                              Gemini LLM
#                                   |
#                                   v
#                               Response


import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.prompts import ChatPromptTemplate


# =====================================================
# 1. CONNECT TO GEMINI (CLOUD LLM SERVER)
# =====================================================
# Google GenAI SDK is used to connect to Gemini.
#
# API key:
# Authenticates your application with Google's Gemini API.
# Store the key in a .env file instead of hardcoding it.

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


# =====================================================
# 2. SELECT THE LANGUAGE MODEL
# =====================================================
# Specify the Gemini model that will process the prompt
# and generate answers.

model = "gemini-3.5-flash-lite"


# =====================================================
# 3. DEFINE THE NOT-FOUND MESSAGE
# =====================================================
# This is the exact message the model should return
# when the answer is not available in the provided sources.

NOT_FOUND = "I couldn't find this in the provided sources."


# =====================================================
# 4. DEFINE THE SYSTEM INSTRUCTIONS
# =====================================================
# System instructions define the behaviour of the LLM.
#
# These rules ensure that the model:
# 1. Uses ONLY the provided sources.
# 2. Cites factual statements using source IDs.
# 3. Returns NOT_FOUND if information is missing.
# 4. Does not guess or invent information.
# 5. Keeps answers within 3 sentences.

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
# 5. CREATE THE PROMPT TEMPLATE (LANGCHAIN COMPONENT)
# =====================================================
# ChatPromptTemplate is a LangChain component.
#
# It defines the structure of the conversation.
#
# SYSTEM MESSAGE:
# Contains instructions that control the LLM.
#
# HUMAN MESSAGE:
# Contains the source documents and user's question.
#
# {sources} and {question} are placeholders.
# Actual values will be inserted in Step 8.

grounded_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES),
    ("human", "Sources:\n{sources}\n\nQuestion: {question}")
])


# =====================================================
# 6. PROVIDE THE SOURCE DOCUMENTS
# =====================================================
# These documents provide the knowledge that the LLM
# must use to answer the user's question.
#
# S1 and S2 are source IDs used for citations.
#
# In this example, sources are manually provided.
# No automatic document retrieval is performed.

sources = """
[S1] Students who miss a final exam must submit a medical certificate within 5 working days.
A make-up exam is then scheduled by the department.

[S2] Late assignments lose 10% of marks per day.
"""


# =====================================================
# 7. DEFINE THE USER QUESTION
# =====================================================
# This is the question the user wants the LLM to answer.
# The answer must be based only on the provided sources.

question = "What happens if a student misses a final exam?"


# =====================================================
# 8. FORMAT THE PROMPT USING LANGCHAIN
# =====================================================
# format_messages() inserts the actual source documents
# and user question into the prompt template.
#
# It generates formatted LangChain message objects:
# - SystemMessage
# - HumanMessage
#
# These messages contain the instructions, sources
# and question and are ready to send to the LLM.

messages = grounded_prompt.format_messages(
    sources=sources,
    question=question
)


# =====================================================
# 9. MAP LANGCHAIN ROLES TO GEMINI API ROLES
# =====================================================
# LangChain uses the following message types:
# - system
# - human
# - ai
#
# We map these to the corresponding conversation roles.
#
# Gemini uses:
# - system_instruction for system instructions
# - user for user messages
# - model for assistant messages
#
# Unlike the OpenAI-compatible API, Gemini handles
# system instructions separately from conversation contents.

role_map = {
    "system": "system",
    "human": "user",
    "ai": "assistant"
}


# =====================================================
# 10. SEND THE FORMATTED PROMPT TO GEMINI (LLM)
# =====================================================
# client.models.generate_content() sends the messages
# to the selected Gemini model.
#
# system_instruction:
# Contains the system instructions.
#
# contents:
# Contains the source documents and user question.
#
# The loop converts each LangChain message into
# the format expected by Gemini's native API.
#
# temperature=0:
# Makes responses more consistent and less random.

system_instruction = None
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


response = client.models.generate_content(
    model=model,
    contents=gemini_messages,
    config=types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0
    )
)


# =====================================================
# 11. PRINT THE FINAL ANSWER
# =====================================================
# response.text extracts the generated text from
# Gemini's API response.
#
# Finally, print the answer produced by Gemini.

print(response.text)
