
import os
import time
from dotenv import load_dotenv

from google import genai
from google.genai import types, errors

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

from langchain_community.retrievers import BM25Retriever


# =====================================================
# 1. CONNECT TO GEMINI
# =====================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


# =====================================================
# 2. SELECT THE GEMINI MODEL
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
6. For simple calculations, calculate using information
   explicitly provided in the sources.
"""


# =====================================================
# 5. CREATE THE DOCUMENT COLLECTION
# =====================================================
# Each Document contains:
# - page_content: Actual document text.
# - metadata: Additional information about the document.
#
# BM25 will search through page_content.
# Metadata helps us identify the original source.

documents = [

    Document(
        page_content="""
        The cafe opens at 9 AM and closes at 11 PM.
        A cup of tea costs PKR 150.
        Coffee costs PKR 250.
        """,
        metadata={"source": "S1", "category": "cafe"}
    ),

    Document(
        page_content="""
        Students can borrow 3 books at a time.
        Books must be returned within 14 days.
        Late returns cost PKR 20 per book per day.
        Students can renew books once for another 7 days.
        """,
        metadata={"source": "S2", "category": "library"}
    ),

    Document(
        page_content="""
        The university gym opens at 6 AM and closes at 10 PM.
        Monthly gym membership costs PKR 4,000.
        Towels are provided free of charge.
        """,
        metadata={"source": "S3", "category": "gym"}
    ),

    Document(
        page_content="""
        Students must maintain at least 75 percent attendance
        to be eligible for final examinations.
        Students with attendance below 75 percent
        are not eligible for final examinations.
        """,
        metadata={"source": "S4", "category": "university"}
    ),

    Document(
        page_content="""
        The university library operates from Monday to Saturday.
        Its opening hours are 8 AM to 8 PM.
        Students must present a valid university ID card
        to borrow books.
        """,
        metadata={"source": "S5", "category": "library"}
    ),

    Document(
        page_content="""
        The computer laboratory is open from 9 AM to 5 PM,
        Monday to Friday.
        Students must register with the IT department
        to access specialized software.
        """,
        metadata={"source": "S6", "category": "computer_lab"}
    ),

    Document(
        page_content="""
        Students can apply for scholarships through
        the student affairs department.
        Applications must be submitted before 30 September.
        Students must provide their latest academic transcript
        and a family income certificate.
        """,
        metadata={"source": "S7", "category": "scholarship"}
    ),

    Document(
        page_content="""
        Python was created by Guido van Rossum.
        Python was first released in 1991.
        Python is a high-level, general-purpose programming
        language.
        """,
        metadata={"source": "S8", "category": "programming"}
    )
]


# =====================================================
# 6. CREATE BM25 RETRIEVER
# =====================================================
# BM25Retriever indexes documents using BM25 ranking.
#
# search_kwargs:
# k=3 means retrieve the top 3 relevant documents.
#
# No embedding model or vector database is required.

retriever = BM25Retriever.from_documents(
    documents,
    k=3
)


# =====================================================
# 7. CREATE FUNCTION TO RETRIEVE DOCUMENTS
# =====================================================
# This function accepts a user question.
#
# BM25 searches the indexed documents and returns
# the most relevant documents.

def retrieve_documents(question):

    retrieved_docs = retriever.invoke(question)

    return retrieved_docs


# =====================================================
# 8. CREATE FUNCTION TO FORMAT RETRIEVED SOURCES
# =====================================================
# Convert retrieved Document objects into text.
#
# Include source IDs so Gemini can cite the sources.

def format_sources(docs):

    formatted_sources = []

    for doc in docs:

        source_id = doc.metadata.get("source", "Unknown")

        formatted_sources.append(
            f"[{source_id}]\n{doc.page_content.strip()}"
        )

    return "\n\n".join(formatted_sources)


# =====================================================
# 9. CREATE LANGCHAIN PROMPT TEMPLATE
# =====================================================

grounded_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_RULES),
    (
        "human",
        "Retrieved Sources:\n{sources}\n\nQuestion: {question}"
    )
])


# =====================================================
# 10. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    # Extract LangChain message objects
    messages = prompt_value.to_messages()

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

    # Handle Gemini rate limits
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

            time.sleep(5)

            return response.text

        except errors.ClientError as e:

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
# 11. WRAP GEMINI FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 12. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 13. CREATE RAG CHAIN
# =====================================================
# Flow:
#
# User Question
#      |
#      v
# BM25 Retriever
#      |
#      v
# Retrieved Documents
#      |
#      v
# Format Sources
#      |
#      v
# Grounded Prompt
#      |
#      v
# Gemini LLM
#      |
#      v
# Output Parser
#      |
#      v
# Final Answer

rag_chain = (
    RunnableLambda(
        lambda x: {
            "question": x["question"],
            "sources": format_sources(
                retrieve_documents(x["question"])
            )
        }
    )
    | grounded_prompt
    | llm
    | parser
)


# =====================================================
# 14. CREATE REUSABLE ASK FUNCTION
# =====================================================

def ask(question):

    response = rag_chain.invoke({
        "question": question
    })

    return response


# =====================================================
# 15. TEST BM25 RETRIEVAL
# =====================================================

print("\n--- BM25 RAG: Single Question ---")

question = "How many books can students borrow?"

retrieved_docs = retrieve_documents(question)

print("\nRetrieved Documents:")

for doc in retrieved_docs:

    print(
        f"\nSource: {doc.metadata['source']}"
    )

    print(doc.page_content.strip())


# =====================================================
# 16. GENERATE ANSWER USING GEMINI
# =====================================================

print("\n--- Generated Answer ---")

print("Question:", question)
print("Answer:", ask(question))


# =====================================================
# 17. TEST MULTIPLE QUESTIONS
# =====================================================

print("\n--- BM25 RAG: Multiple Questions ---")

questions = [

    "What time does the cafe open?",

    "How much does coffee cost?",

    "What is the late book return fine?",

    "What is the minimum attendance requirement?",

    "When must scholarship applications be submitted?",

    "Who created Python?",

    "Does the university provide hostel accommodation?",

    "How can students access specialized computer software?"

]

for q in questions:

    print("\nQUESTION:", q)

    answer = ask(q)

    print("ANSWER:", answer)

    print("-" * 60)


# =====================================================
# 18. END
# =====================================================

print("\n--- BM25 RAG Activity Completed ---")
