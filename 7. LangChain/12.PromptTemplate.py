
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.messages import HumanMessage, AIMessage


# ==========================================
# 1. CONNECT TO GEMINI
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 2. DEFINE STORE POLICY
# ==========================================

POLICY = """
1. Books can be returned within 7 days.
2. Refunds are processed within 5 business days.
3. Free delivery is available for orders above Rs. 3000.
4. Damaged books can be replaced free of charge.
5. Orders cannot be cancelled after shipping.
"""


# ==========================================
# 3. CUSTOMER EMAIL
# ==========================================

customer_email = """
I received a damaged book yesterday.
Can I get a replacement?
"""


# ==========================================
# 4. CREATE CHAT PROMPT TEMPLATE
# ==========================================

support_prompt = ChatPromptTemplate.from_messages([

    # System message
    (
        "system",
        """
        You are the support assistant for {shop}.

        Reply in under {max_words} words.

        Use only facts inside the policy below.

        <policy>
        {policy}
        </policy>
        """
    ),

    # Previous conversation
    MessagesPlaceholder(
        variable_name="history",
        optional=True
    ),

    # Current customer email
    (
        "human",
        """
        <email>
        {email}
        </email>
        """
    )

])


# ==========================================
# 5. FIX SOME VARIABLES
# ==========================================

bookstore = support_prompt.partial(
    shop="Readers Corner",
    max_words=120
)


# ==========================================
# 6. PROVIDE INPUT AND CONVERSATION HISTORY
# ==========================================

prompt_values = {

    "policy": POLICY,

    "email": customer_email,

    "history": [
        HumanMessage(content="Hi"),

        AIMessage(
            content="Hello! How can I help you?"
        )
    ]

}


# ==========================================
# 7. GENERATE MESSAGES
# ==========================================

msgs = bookstore.invoke(prompt_values).to_messages()


print("\nGENERATED PROMPT MESSAGES")
print("=" * 50)

for message in msgs:

    print(f"\n{message.type.upper()}:")

    print(message.content)


# ==========================================
# 8. SEND PROMPT TO GEMINI
# ==========================================

print("\n\nAI RESPONSE")
print("=" * 50)


# Extract system instruction and conversation messages

system_instruction = ""

conversation = []

for message in msgs:

    if message.type == "system":

        system_instruction = message.content

    elif message.type == "human":

        conversation.append({
            "role": "user",
            "parts": [{"text": message.content}]
        })

    elif message.type == "ai":

        conversation.append({
            "role": "model",
            "parts": [{"text": message.content}]
        })


# Call Gemini

response = client.models.generate_content(

    model=MODEL,

    contents=conversation,

    config=types.GenerateContentConfig(

        system_instruction=system_instruction,

        temperature=0

    )

)


print(response.text)
