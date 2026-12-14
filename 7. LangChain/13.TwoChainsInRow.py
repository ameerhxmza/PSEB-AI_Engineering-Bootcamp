
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser


# =====================================================
# 1. CONNECT TO GEMINI
# =====================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)


# =====================================================
# 2. SELECT MODEL
# =====================================================

model = "gemini-3.5-flash-lite"


# =====================================================
# 3. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    messages = prompt_value.to_messages()

    system_instruction = ""

    conversation = []

    for msg in messages:

        if msg.type == "system":

            system_instruction = msg.content

        elif msg.type == "human":

            conversation.append({
                "role": "user",
                "parts": [{"text": msg.content}]
            })

        elif msg.type == "ai":

            conversation.append({
                "role": "model",
                "parts": [{"text": msg.content}]
            })

    response = client.models.generate_content(

        model=model,

        contents=conversation,

        config=types.GenerateContentConfig(

            system_instruction=system_instruction,

            temperature=0

        )

    )

    return response.text.strip()


# =====================================================
# 4. WRAP FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 5. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 6. CREATE FIRST PROMPT FUNCTION
# =====================================================
# This function creates the slogan prompt template.
# It accepts the shop name as input.

def slogan_prompt():

    return ChatPromptTemplate.from_template(
        "Write a 5-word slogan for a {shop}. "
        "Reply with the slogan only."
    )


# =====================================================
# 7. CREATE SECOND PROMPT FUNCTION
# =====================================================
# This function creates the translation prompt template.
# It accepts the generated slogan through {text}.

def translate_prompt():

    return ChatPromptTemplate.from_template(
        "Translate into Urdu. "
        "Reply with the translation only:\n{text}"
    )


# =====================================================
# 8. CREATE FIRST CHAIN: SLOGAN GENERATOR
# =====================================================

slogan_chain = (
    slogan_prompt()
    | llm
    | parser
)


# =====================================================
# 9. CREATE SECOND CHAIN: URDU TRANSLATOR
# =====================================================

translate_chain = (
    translate_prompt()
    | llm
    | parser
)


# =====================================================
# 10. CONNECT BOTH CHAINS INTO ONE CHAIN
# =====================================================
# First chain generates the slogan.
# Lambda converts the output into {"text": slogan}.
# Second chain receives the slogan and translates it.

both = (
    slogan_chain
    | (lambda s: {"text": s})
    | translate_chain
)


# =====================================================
# 11. INVOKE THE COMPLETE CHAIN
# =====================================================

response = both.invoke({
    "shop": "bakery in Lahore"
})


# =====================================================
# 12. PRINT FINAL OUTPUT
# =====================================================

print("Urdu Translation:", response)
