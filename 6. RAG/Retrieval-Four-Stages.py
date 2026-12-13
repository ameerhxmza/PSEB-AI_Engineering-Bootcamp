import json
import math
import re
import hashlib
from openai import OpenAI


# -----------------------------------------
# CONNECT TO LOCAL OLLAMA
# -----------------------------------------

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)


# -----------------------------------------
# SELECT MODELS
# -----------------------------------------

MODEL = "llama3.2"
EMBED_MODEL = "nomic-embed-text"


# -----------------------------------------
# AI GENERATION FUNCTION
# -----------------------------------------

def ask_ai(system_text, user_text):

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": system_text
            },
            {
                "role": "user",
                "content": user_text
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content.strip()


# -----------------------------------------
# FALLBACK EMBEDDING
# -----------------------------------------

def simple_embed(text, size=64):

    vector = [0.0] * size

    for word in re.findall(r"[a-z0-9]+", text.lower()):

        box = int(
            hashlib.md5(word.encode()).hexdigest(),
            16
        ) % size

        vector[box] += 1

    return vector


# -----------------------------------------
# EMBEDDING FUNCTION
# -----------------------------------------

USING_REAL_EMBEDDINGS = None


def embed(texts):

    global USING_REAL_EMBEDDINGS

    if USING_REAL_EMBEDDINGS is not False:

        try:

            result = client.embeddings.create(
                model=EMBED_MODEL,
                input=texts
            )

            USING_REAL_EMBEDDINGS = True

            return [
                item.embedding
                for item in result.data
            ]

        except Exception:

            USING_REAL_EMBEDDINGS = False

            print(
                "Embedding model unavailable: "
                "using simple word-box vectors."
            )

    return [
        simple_embed(text)
        for text in texts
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

document_vectors = embed(document_texts)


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

    # Create question embedding

    question_vector = embed([question])[0]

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
# Send retrieved context to Ollama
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