
import os
import json
import math
import re
import hashlib
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types


# -----------------------------------------
# LOAD ENVIRONMENT VARIABLES
# -----------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")


# -----------------------------------------
# CONNECT TO GEMINI API
# -----------------------------------------

client = genai.Client(api_key=API_KEY)


# -----------------------------------------
# SELECT MODELS
# -----------------------------------------

MODEL = "gemini-3.5-flash-lite"

EMBED_MODEL = "gemini-embedding-001"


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

    return response.text.strip()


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


def embed(texts, task_type="RETRIEVAL_DOCUMENT"):

    global USING_REAL_EMBEDDINGS

    if USING_REAL_EMBEDDINGS is not False:

        try:

            result = client.models.embed_content(

                model=EMBED_MODEL,

                contents=texts,

                config=types.EmbedContentConfig(

                    task_type=task_type

                )

            )

            USING_REAL_EMBEDDINGS = True

            return [
                item.values
                for item in result.embeddings
            ]

        except Exception as e:

            USING_REAL_EMBEDDINGS = False

            print(
                "Gemini embedding unavailable:",
                e
            )

            print(
                "Using simple word-box vectors instead."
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

    print(d["id"], "|", d["text"])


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
        "|",
        item["year"],
        "|",
        item["dept"],
        "|",
        item["text"]
    )


# -----------------------------------------
# STEP 3A: SEMANTIC SEARCH
# Understand meaning, context and intent
# Using cosine similarity
# -----------------------------------------

def semantic_search(
    question,
    top_k=3,
    year=None,
    dept=None
):

    question_vector = embed(
        [question],
        task_type="RETRIEVAL_QUERY"
    )[0]

    scores = []

    for doc_id, item in index.items():

        if year is not None and item["year"] != year:
            continue

        if dept is not None and item["dept"] != dept:
            continue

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

    scores.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return scores[:top_k]


# -----------------------------------------
# STEP 3B: KEYWORD SEARCH
# BM25 ALGORITHM
# -----------------------------------------

def tokenize(text):

    return re.findall(
        r"[a-z0-9\-]+",
        text.lower()
    )


def bm25_scores(
    query,
    docs,
    k1=1.5,
    b=0.75
):

    doc_words = [
        tokenize(d["text"])
        for d in docs
    ]

    N = len(docs)

    if N == 0:
        return []

    avg_len = (
        sum(len(w) for w in doc_words) / N
    )

    scores = []

    for words in doc_words:

        score = 0.0

        for term in tokenize(query):

            df = sum(
                1 for w in doc_words
                if term in w
            )

            idf = math.log(
                (N - df + 0.5) / (df + 0.5) + 1
            )

            tf = words.count(term)

            if tf > 0 and avg_len > 0:

                score += (
                    idf * tf * (k1 + 1)
                    /
                    (
                        tf + k1 * (
                            1 - b + b * len(words) / avg_len
                        )
                    )
                )

        scores.append(score)

    return scores


# -----------------------------------------
# KEYWORD SEARCH FUNCTION
# -----------------------------------------

# In BM25 (Best Matching 25), b is a parameter
# that controls how much document length affects
# the relevance score.

# b = 0: Document length has no effect.
# b = 0.5: Moderate document length normalization.
# b = 1: Full document length normalization.
# Default value is usually 0.75.


def keyword_search(
    query,
    k=3,
    year=None,
    dept=None
):

    # Apply metadata filters first

    filtered_docs = [

        d for d in DOCS

        if (year is None or d["year"] == year)

        and (dept is None or d["dept"] == dept)

    ]

    scores = bm25_scores(
        query,
        filtered_docs
    )

    ranked = sorted(

        zip(
            scores,
            [d["id"] for d in filtered_docs],
            [d["text"] for d in filtered_docs]
        ),

        reverse=True

    )

    return [
        r for r in ranked
        if r[0] > 0
    ][:k]


# -----------------------------------------
# TEST KEYWORD SEARCH
# -----------------------------------------

print("\nBM25 KEYWORD SEARCH:")

for q in [
    "BK-1042",
    "late assignments",
    "get my money back"
]:

    results = keyword_search(q)

    print(
        f"\n'{q}' ->",
        [
            (round(s, 2), i)
            for s, i, _ in results
        ]
    )


# -----------------------------------------
# STEP 3C: COMBINED RETRIEVAL
# Semantic + Keyword Search
# -----------------------------------------

def hybrid_search(
    query,
    top_k=3,
    year=None,
    dept=None,
    semantic_weight=0.5
):

    # Get semantic results

    semantic_results = semantic_search(
        query,
        top_k=len(DOCS),
        year=year,
        dept=dept
    )

    # Get keyword results

    keyword_results = keyword_search(
        query,
        k=len(DOCS),
        year=year,
        dept=dept
    )

    # Convert BM25 results into a dictionary

    keyword_map = {
        doc_id: score
        for score, doc_id, text in keyword_results
    }

    # Normalize scores using min-max normalization

    semantic_values = [
        item["score"]
        for item in semantic_results
    ]

    keyword_values = list(
        keyword_map.values()
    )

    def normalize(value, values):

        if not values:
            return 0.0

        minimum = min(values)
        maximum = max(values)

        if maximum == minimum:
            return 1.0 if value > 0 else 0.0

        return (
            (value - minimum)
            /
            (maximum - minimum)
        )

    combined = {}

    for item in semantic_results:

        doc_id = item["id"]

        semantic_score = normalize(
            item["score"],
            semantic_values
        )

        keyword_score = normalize(
            keyword_map.get(doc_id, 0.0),
            keyword_values
        )

        final_score = (

            semantic_weight * semantic_score

            +

            (1 - semantic_weight) * keyword_score

        )

        combined[doc_id] = {

            "id": doc_id,

            "text": item["text"],

            "year": item["year"],

            "dept": item["dept"],

            "semantic_score": semantic_score,

            "keyword_score": keyword_score,

            "score": final_score

        }

    ranked = sorted(
        combined.values(),
        key=lambda x: x["score"],
        reverse=True
    )

    return ranked[:top_k]


# -----------------------------------------
# ASK A QUESTION
# -----------------------------------------

question = "What is the late assignment penalty?"


# -----------------------------------------
# RETRIEVE USING HYBRID SEARCH
# -----------------------------------------

results = hybrid_search(

    query=question,

    top_k=3,

    year=2026,

    dept="school",

    semantic_weight=0.5

)


print("\nHYBRID SEARCH RESULTS:")

for item in results:

    print(
        "ID:", item["id"],
        "| Combined:", round(item["score"], 4),
        "| Semantic:", round(item["semantic_score"], 4),
        "| Keyword:", round(item["keyword_score"], 4),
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
5. If documents conflict, explain the conflict.
6. Mention document IDs when possible.

SOURCE DOCUMENTS:

{context}

QUESTION:

{question}

ANSWER:
"""

    answer = ask_ai(

        system_text=(
            "You are a helpful RAG assistant. "
            "Use only the supplied documents. "
            "Never invent facts."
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
