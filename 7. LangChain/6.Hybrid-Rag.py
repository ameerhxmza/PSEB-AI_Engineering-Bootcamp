
import os
import numpy as np
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

CHAT_MODEL = "gemini-3.5-flash-lite"

EMBED_MODEL = "gemini-embedding-001"


# ==================================================
# 2. DOCUMENTS
# ==================================================

documents = {
    "D1": "Order BK-1042 has been shipped. It is currently in transit.",

    "D2": "Customers can request a refund for damaged items within 14 days of delivery.",

    "D3": "Refunds above PKR 5,000 require manager approval. Never promise approval.",

    "D4": "Delivery inside Pakistan takes 3-7 working days.",

    "D5": "Customers can contact support for billing issues, duplicate charges and payment problems."
}


# ==================================================
# 3. KEYWORD SEARCH
# Find documents with matching words
# ==================================================

def keyword_search(question, k=5):

    results = []

    question_words = set(
        re.findall(r"\b[a-z0-9-]+\b", question.lower())
    )

    for doc_id, text in documents.items():

        document_words = set(
            re.findall(r"\b[a-z0-9-]+\b", text.lower())
        )

        score = len(question_words & document_words)

        if score > 0:
            results.append((score, doc_id, text))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return results[:k]


# ==================================================
# 4. CREATE DOCUMENT EMBEDDINGS
# Convert documents into numerical vectors
# ==================================================

print("Creating document embeddings...")

doc_ids = list(documents.keys())
doc_texts = list(documents.values())


# Gemini document embeddings

embedding_response = client.models.embed_content(

    model=EMBED_MODEL,

    contents=doc_texts,

    config=types.EmbedContentConfig(

        task_type="RETRIEVAL_DOCUMENT"

    )

)

doc_vectors = [
    item.values
    for item in embedding_response.embeddings
]

print("Document embeddings created!")


# ==================================================
# 5. COSINE SIMILARITY
# Compare two vectors
# ==================================================

def cosine_similarity(a, b):

    a = np.array(a)
    b = np.array(b)

    denominator = (
        np.linalg.norm(a) * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return np.dot(a, b) / denominator


# ==================================================
# 6. VECTOR SEARCH
# Find documents with similar meaning
# ==================================================

def vector_search(question, k=5):

    # Generate query embedding using Gemini

    query_response = client.models.embed_content(

        model=EMBED_MODEL,

        contents=question,

        config=types.EmbedContentConfig(

            task_type="RETRIEVAL_QUERY"

        )

    )

    query_vector = query_response.embeddings[0].values

    results = []

    for i, doc_vector in enumerate(doc_vectors):

        score = cosine_similarity(
            query_vector,
            doc_vector
        )

        doc_id = doc_ids[i]
        text = documents[doc_id]

        results.append((score, doc_id, text))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return results[:k]


# ==================================================
# 7. RECIPROCAL RANK FUSION (RRF)
# Combine keyword and vector rankings
# ==================================================

def rrf(*rankings, k=60):

    totals = {}

    for ranking in rankings:

        for rank, doc_id in enumerate(ranking, start=1):

            totals[doc_id] = (
                totals.get(doc_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        totals.items(),
        key=lambda x: x[1],
        reverse=True
    )


# ==================================================
# 8. HYBRID SEARCH
# Combine keyword and vector search
# ==================================================

def hybrid_search(question, k=3):

    keyword_ids = [
        doc_id
        for _, doc_id, _ in keyword_search(question, k=5)
    ]

    vector_ids = [
        doc_id
        for _, doc_id, _ in vector_search(question, k=5)
    ]

    print("  keyword:", keyword_ids)
    print("  vector :", vector_ids)

    return rrf(keyword_ids, vector_ids)[:k]


# ==================================================
# 9. GENERATION WITH GEMINI
# Give retrieved documents to Gemini
# ==================================================

def generate_answer(question, retrieved_ids):

    source_text = ""

    for doc_id in retrieved_ids:

        source_text += (
            f"\n[{doc_id}] {documents[doc_id]}\n"
        )

    prompt = f"""
    Answer the question using ONLY the sources below.

    Do not invent information.
    If the answer is unavailable, say "Not found".
    Cite the document IDs used in your answer.

    SOURCES:
    {source_text}

    QUESTION:
    {question}
    """

    response = client.models.generate_content(

        model=CHAT_MODEL,

        contents=prompt,

        config=types.GenerateContentConfig(

            system_instruction=(
                "You are a helpful customer support assistant."
            ),

            temperature=0

        )

    )

    return response.text


# ==================================================
# 10. TEST HYBRID SEARCH + GENERATION
# ==================================================

questions = [
    "BK-1042 shipped",
    "request a refund",
    "refund damaged items",
]

for q in questions:

    print("\n" + "=" * 60)

    print("QUESTION:", q)

    # Hybrid retrieval

    results = hybrid_search(q, k=3)

    print("\nHYBRID RESULTS:")

    for doc_id, score in results:

        print(doc_id, round(score, 4))

    # Extract retrieved document IDs

    retrieved_ids = [
        doc_id
        for doc_id, score in results
    ]

    # Generate final answer

    if retrieved_ids:

        answer = generate_answer(
            q,
            retrieved_ids
        )

        print("\nGEMINI ANSWER:")
        print(answer)

    else:

        print("\nNo relevant documents found.")

    print("=" * 60)


# ==================================================
# END
# ==================================================

print("\nRAG PIPELINE COMPLETED!")
