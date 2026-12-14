
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


# =====================================================
# 1. CONNECT TO GEMINI
# =====================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)


# =====================================================
# 2. SELECT THE MODEL
# =====================================================

model = "gemini-3.5-flash-lite"


# =====================================================
# 3. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    # Extract LangChain message objects
    messages = prompt_value.to_messages()

    system_instruction = ""

    conversation = []

    # Convert LangChain messages into Gemini format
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

    # Send request to Gemini
    response = client.models.generate_content(

        model=model,

        contents=conversation,

        config=types.GenerateContentConfig(

            system_instruction=system_instruction,

            temperature=0

        )

    )

    # Return generated answer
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
# 6. CREATE MEMORY PROMPT
# =====================================================
# MessagesPlaceholder inserts previous conversation
# messages into the prompt.
#
# history contains previous questions and answers.
# question contains the current user question.

memory_prompt = ChatPromptTemplate.from_messages([

    ("system", "You are a friendly assistant. Keep answers short."),

    MessagesPlaceholder("history"),

    ("human", "{question}")

])


# =====================================================
# 7. CREATE MEMORY CHAIN
# =====================================================
# Prompt ---> LLM ---> Parser

memory_chain = memory_prompt | llm | parser


# =====================================================
# 8. CREATE CONVERSATION HISTORY
# =====================================================
# This list stores previous user questions
# and assistant answers.

history = []


# =====================================================
# 9. CREATE CHAT FUNCTION
# =====================================================
# This function:
#
# 1. Receives the user's question.
# 2. Passes previous history to the chain.
# 3. Generates an answer.
# 4. Saves the user's question in history.
# 5. Saves the assistant's answer in history.
# 6. Returns the answer.

def chat(question):

    # Execute chain with previous conversation history
    answer = memory_chain.invoke({

        "history": history,

        "question": question

    })

    # Remember user's question
    history.append(
        HumanMessage(content=question)
    )

    # Remember assistant's answer
    history.append(
        AIMessage(content=answer)
    )

    return answer

# =====================================================
# 10. START CONVERSATION
# =====================================================

print("========== CHATBOT STARTED ==========")
print("Type your questions below.")
print("You can exit anytime by typing 'exit' or 'quit'.\n")


while True:

    # Get user question
    userQuery = input("User: ").strip()

    # Exit condition
    if userQuery.lower() in ["exit", "quit", "bye"]:
        print("Assistant: Goodbye! Have a nice day.")
        break

    # Prevent empty questions
    if not userQuery:
        print("Assistant: Please enter a question.")
        continue

    # Generate assistant response
    answer = chat(userQuery)

    print("Assistant:", answer)

    # Ask whether user wants to continue
    nextQuery = input(
        "\nDo you want to ask another question? (yes/no): "
    ).strip().lower()

    if nextQuery not in ["yes", "y"]:
        print("\nAssistant: Conversation ended. Goodbye!")
        break


# =====================================================
# 11. DISPLAY REMEMBERED MESSAGES
# =====================================================

print("\nMessages remembered:", len(history))

# =====================================================
# 11. DISPLAY REMEMBERED MESSAGES
# =====================================================

print("\nMessages remembered:", len(history))
