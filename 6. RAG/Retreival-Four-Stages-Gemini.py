
import os
import math

from dotenv import load_dotenv
from google import genai
from google.genai import types


# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY not found in .env")


# -----------------------------------------
# CONNECT TO GEMINI
# -----------------------------------------

client = genai.Client(api_key=api_key)


# -----------------------------------------
# SELECT MODELS
# -----------------------------------------

# -----------------------------------------
# SELECT GEMINI MODELS
# -----------------------------------------

MODEL = "gemini-3.5-flash-lite"

EMBED_MODEL = "gemini-embedding-001"

USING_REAL_EMBEDDINGS = True


# -----------------------------------------
# AI GENERATION FUNCTION
# -----------------------------------------

def ask_ai(system_text, user_text):

    response = client.models.generate_content(

        model=MODEL,

        contents=user_text,

        config=types.GenerateContentConfig(

            system_instruction=system_text,

            temperature=0

        )

    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text.strip()


# -----------------------------------------
# EMBEDDING FUNCTION
# -----------------------------------------

def embed(texts, task_type="RETRIEVAL_DOCUMENT"):

    if isinstance(texts, str):
        texts = [texts]

    if not texts:
        return []

    result = client.models.embed_content(

        model=EMBED_MODEL,

        contents=texts,

        config=types.EmbedContentConfig(

            task_type=task_type

        )

    )

    if not result.embeddings:
        raise RuntimeError("Gemini returned no embeddings.")

    return [
        item.values
        for item in result.embeddings
    ]


# -----------------------------------------
# COSINE SIMILARITY
# -----------------------------------------

def cosine(a, b):

    dot = sum(
        x * y for x, y in zip(a, b)
    )

    size_a = math.sqrt(
        sum(x * x for x in a)
    )

    size_b = math.sqrt(
        sum(x * x for x in b)
    )

    if size_a == 0 or size_b == 0:
        return 0.0

    return dot / (size_a * size_b)


# -----------------------------------------
# STEP 1: INGESTION
# Store documents with metadata
# -----------------------------------------

DOCS = [

    {
        "id": "S1",
        "text": "Refunds are given within 14 days for damaged items.",
        "year": 2026,
        "dept": "shop"
    },

    {
        "id": "S2",
        "text": "Delivery inside Pakistan takes 3 to 7 working days.",
        "year": 2026,
        "dept": "shop"
    },

    {
        "id": "S3",
        "text": "Order BK-1042 was shipped on Monday.",
        "year": 2026,
        "dept": "orders"
    },

    {
        "id": "S4",
        "text": "Late assignments lose 10% of marks per day.",
        "year": 2026,
        "dept": "school"
    },

    {
        "id": "S5",
        "text": "Late assignments lose 5% of marks per day.",
        "year": 2025,
        "dept": "school"
    },

    {
        "id": "S6",
        "text": "The library opens at 8 AM on weekdays.",
        "year": 2026,
        "dept": "school"
    }

]


print("\nINGESTED DOCUMENTS:")

for d in DOCS:

    print(
        d["id"],
        "|",
        d["text"]
    )


# -----------------------------------------
# STEP 2: INDEXING
# Generate embeddings and preserve metadata
# -----------------------------------------

document_texts = [
    d["text"] for d in DOCS
]

document_vectors = embed(

    document_texts,

    task_type="RETRIEVAL_DOCUMENT"

)


index = {}

for i, doc in enumerate(DOCS):

    index[doc["id"]] = {

        "text": doc["text"],

        "year": doc["year"],

        "dept": doc["dept"],

        "embedding": document_vectors[i]

    }


print("\nINDEX CREATED:")

for doc_id, item in index.items():

    print(
        doc_id,
        "| Year:",
        item["year"],
        "| Department:",
        item["dept"],
        "| Text:",
        item["text"]
    )


print(
    "\nUsing real embeddings:",
    USING_REAL_EMBEDDINGS
)


# -----------------------------------------
# STEP 3: RETRIEVAL
# Semantic search + metadata filtering
# -----------------------------------------

def retrieve(
    question,
    top_k=2,
    year=None,
    dept=None
):

    # Generate query embedding

    question_vector = embed(

        [question],

        task_type="RETRIEVAL_QUERY"

    )[0]

    scores = []

    # Search indexed documents

    for doc_id, item in index.items():

        # Filter by year

        if year is not None:

            if item["year"] != year:
                continue

        # Filter by department

        if dept is not None:

            if item["dept"] != dept:
                continue

        # Calculate similarity

        score = cosine(

            question_vector,

            item["embedding"]

        )

        scores.append({

            "id": doc_id,

            "text": item["text"],

            "year": item["year"],

            "dept": item["dept"],

            "score": score

        })

    # Sort highest similarity first

    scores.sort(

        key=lambda x: x["score"],

        reverse=True

    )

    # Return top matching documents

    return scores[:top_k]


# -----------------------------------------
# ASK A QUESTION
# -----------------------------------------

question = "What is the late assignment penalty?"


# -----------------------------------------
# RETRIEVE RELEVANT DOCUMENTS
# -----------------------------------------

results = retrieve(

    question=question,

    top_k=2,

    year=2026,

    dept="school"

)


print("\nRETRIEVED DOCUMENTS:")

for item in results:

    print(

        "ID:", item["id"],

        "| Score:", round(item["score"], 4),

        "| Year:", item["year"],

        "| Department:", item["dept"],

        "| Text:", item["text"]

    )


# -----------------------------------------
# STEP 4: GENERATION
# Send retrieved context to Gemini
# -----------------------------------------

if results:

    context = "\n".join(

        f"Document ID: {item['id']}\n"
        f"Year: {item['year']}\n"
        f"Department: {item['dept']}\n"
        f"Content: {item['text']}"

        for item in results

    )


    prompt = f"""
Answer the question using ONLY the supplied documents.

Rules:
1. Use only the supplied source.
2. Do not use outside knowledge.
3. Do not invent information.
4. If the answer is unavailable, say:
   I don't know.
5. If multiple documents conflict, explain the conflict.
6. Mention the document ID when possible.

SOURCE DOCUMENTS:

{context}

QUESTION:

{question}

ANSWER:
"""


    answer = ask_ai(

        system_text=(

            "You are a helpful RAG assistant. "

            "Answer using only the supplied documents. "

            "Do not invent facts."

        ),

        user_text=prompt

    )


    print("\nAI GENERATED ANSWER:")

    print(answer)


else:

    print("\nNo relevant document found.")


# -----------------------------------------
# END
# -----------------------------------------

print("\nRAG PIPELINE COMPLETED!")
