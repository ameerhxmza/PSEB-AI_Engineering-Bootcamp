
import os
import re
import time
import math

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==========================================
# 1. GEMINI CONNECTION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

EMBED_MODEL = "gemini-embedding-001"


# ==========================================
# 2. EMBEDDING FUNCTION
# ==========================================

def embed(text):

    response = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    return response.embeddings[0].values


# ==========================================
# 3. COSINE SIMILARITY
# ==========================================

def cosine_similarity(a, b):

    dot = sum(x * y for x, y in zip(a, b))

    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot / (norm_a * norm_b)


# ==========================================
# 4. INITIAL DOCUMENTS
# ==========================================

DOCS = [
    {
        "id": "S1",
        "text": "Students must pay their fees before the deadline.",
        "year": 2026,
        "dept": "accounts"
    },
    {
        "id": "S2",
        "text": "Refunds are given within 14 days for damaged items.",
        "year": 2026,
        "dept": "accounts"
    },
    {
        "id": "S3",
        "text": "The school library opens at 8 AM on weekdays.",
        "year": 2025,
        "dept": "school"
    },
    {
        "id": "S4",
        "text": "The canteen serves breakfast and lunch.",
        "year": 2026,
        "dept": "school"
    },
    {
        "id": "S5",
        "text": "Students must wear their uniforms every day.",
        "year": 2025,
        "dept": "school"
    }
]


# ==========================================
# 5. CREATE INITIAL VECTOR INDEX
# ==========================================

print("Building initial index...")

index = []

for doc in DOCS:

    index.append({
        "id": doc["id"],
        "text": doc["text"],
        "vector": embed(doc["text"]),
        "year": doc["year"],
        "dept": doc["dept"]
    })

print("Index created:", len(index), "documents")


# ==========================================
# 6. EMBEDDING CACHE
# ==========================================

print("\n========== EMBEDDING CACHE ==========")

cache = {}
calls = 0

def cached_embed(text):

    global calls

    if text not in cache:

        calls += 1

        print("Generating embedding:", text)

        cache[text] = embed(text)

    else:

        print("Using cached embedding:", text)

    return cache[text]


# ==========================================
# 7. VECTOR SEARCH
# ==========================================

def vector_search(query, k=3):

    query_vector = cached_embed(query)

    results = []

    for item in index:

        score = cosine_similarity(
            query_vector,
            item["vector"]
        )

        results.append((
            score,
            item["id"],
            item["text"]
        ))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return results[:k]


# ==========================================
# 8. MEASURE LATENCY
# ==========================================

print("\n========== LATENCY ==========")

start = time.perf_counter()

results = vector_search("refund for damaged items")

elapsed = time.perf_counter() - start

print(f"One vector search took {elapsed:.3f} seconds")

for score, doc_id, text in results:

    print(f"{doc_id} | Score: {score:.4f} | {text}")


# ==========================================
# 9. TEST EMBEDDING CACHE
# ==========================================

for q in [
    "refund?",
    "refund?",
    "refund?",
    "delivery?"
]:

    cached_embed(q)

print("\nTotal questions: 4")
print("Actual embedding calls:", calls)
print("Cache entries:", len(cache))


# ==========================================
# 10. UPSERT - ADD OR UPDATE DOCUMENT
# ==========================================

print("\n========== UPSERT ==========")

def upsert(doc_id, text, year, dept):

    global index

    # Remove old version if ID already exists

    index = [
        item for item in index
        if item["id"] != doc_id
    ]

    # Generate embedding only for this document

    new_vector = embed(text)

    # Insert updated/new document

    index.append({
        "id": doc_id,
        "text": text,
        "vector": new_vector,
        "year": year,
        "dept": dept
    })

    print("Upsert successful:", doc_id)


# ==========================================
# 11. DELETE DOCUMENT
# ==========================================

def delete(doc_id):

    global index

    old_length = len(index)

    index = [
        item for item in index
        if item["id"] != doc_id
    ]

    if len(index) < old_length:
        print("Deleted:", doc_id)
    else:
        print("Document not found:", doc_id)


# ==========================================
# 12. PERFORM INDEX UPDATES
# ==========================================

# Update S3: library opening time changed

upsert(
    "S3",
    "The library opens at 9 AM on weekdays.",
    2026,
    "school"
)

# Add a new document

upsert(
    "S7",
    "The canteen serves lunch at 1 PM.",
    2026,
    "school"
)

# Delete an old document

delete("S5")


# ==========================================
# 13. DISPLAY FINAL INDEX
# ==========================================

print("\n========== FINAL INDEX ==========")

for item in index:

    print(
        item["id"],
        "|",
        item["text"],
        "|",
        item["year"],
        "|",
        item["dept"]
    )

print("\nTotal documents:", len(index))
