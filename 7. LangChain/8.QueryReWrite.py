
# The code will demonstrate two useful search techniques:
# 1. Query Rewriting: Convert an informal message into a clear search query.
# 2. Query Expansion: Generate three alternative search queries and merge their search results without duplicates.


import os
import re
import math
import time
import random

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai import errors


# ==========================================
# 1. GEMINI CONNECTION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"


# ==========================================
# 2. SAMPLE DOCUMENTS
# ==========================================

DOCS = [
    {
        "id": 1,
        "text": "Refunds are given within 14 days for damaged items."
    },
    {
        "id": 2,
        "text": "Customers can return defective products within two weeks."
    },
    {
        "id": 3,
        "text": "If your product arrives broken, contact support for a refund."
    },
    {
        "id": 4,
        "text": "Delivery usually takes three to five business days."
    },
    {
        "id": 5,
        "text": "Refund requests require an order number and proof of purchase."
    },
    {
        "id": 6,
        "text": "Customers can exchange damaged products for replacement items."
    }
]


# ==========================================
# 3. EMBEDDING FUNCTION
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
# 4. AI FUNCTION
# ==========================================

def ask_ai(system_prompt, user_message):

    max_retries = 4

    for attempt in range(max_retries):

        try:

            response = client.models.generate_content(

                model=MODEL,

                contents=user_message,

                config=types.GenerateContentConfig(

                    system_instruction=system_prompt,

                    temperature=0.3

                )

            )

            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")

            return response.text.strip()

        except errors.ServerError:

            if attempt == max_retries - 1:
                raise

            wait_time = (2 ** attempt) + random.uniform(0, 1)

            print(
                f"Gemini server unavailable. "
                f"Retrying in {wait_time:.1f} seconds..."
            )

            time.sleep(wait_time)

        except errors.ClientError as e:

            if e.code == 429 and attempt < max_retries - 1:

                wait_time = (2 ** attempt) * 10

                print(
                    f"Rate limit reached. "
                    f"Retrying in {wait_time} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise


# temperature=0.3 controls how creative or predictable Gemini's responses are.

# In simple words, it controls the randomness of the model's output.
# 1. Understanding temperature
# Temperature    Behaviour              Example
# 0.0            Very deterministic     Most predictable wording
# 0.3            Low randomness         Consistent, focused answers
# 0.7            More creative          More variation in wording
# 1.0            Higher randomness      More diverse responses


# ==========================================
# 5. COSINE SIMILARITY
# ==========================================

def cosine_similarity(a, b):

    dot_product = sum(x * y for x, y in zip(a, b))

    magnitude_a = math.sqrt(sum(x * x for x in a))
    magnitude_b = math.sqrt(sum(y * y for y in b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0

    return dot_product / (magnitude_a * magnitude_b)


# ==========================================
# 6. PRECOMPUTE DOCUMENT EMBEDDINGS
# ==========================================

print("Creating document embeddings...")

DOC_EMBEDDINGS = {}

for doc in DOCS:

    response = client.models.embed_content(

        model=EMBED_MODEL,

        contents=doc["text"],

        config=types.EmbedContentConfig(

            task_type="RETRIEVAL_DOCUMENT"

        )

    )

    DOC_EMBEDDINGS[doc["id"]] = (
        response.embeddings[0].values
    )

print("Document embeddings ready!")


# ==========================================
# 7. VECTOR SEARCH
# ==========================================

def vector_search(query, k=3):

    query_embedding = embed(query)

    results = []

    for doc in DOCS:

        doc_embedding = DOC_EMBEDDINGS[doc["id"]]

        score = cosine_similarity(
            query_embedding,
            doc_embedding
        )

        results.append((
            score,
            doc["id"],
            doc["text"]
        ))

    results.sort(
        key=lambda x: x[0],
        reverse=True
    )

    return results[:k]


# ==========================================
# 8. QUERY REWRITING
# ==========================================

messy = "money back broken item??"

rewritten = ask_ai(
    """
You are an expert RAG search query rewriter.

Rewrite the user's message into one clear, complete, and search-friendly query.

Rules:
- Understand the user's actual intent, even with informal language, spelling mistakes, or incomplete sentences.
- Replace vague expressions with precise search terms.
- Preserve the original meaning, context, and important details.
- Include relevant synonyms when they improve search relevance.
- Do not invent information, change intent, or add assumptions.
- Keep the query concise and natural.
- Do not answer the user's question.

Return ONLY the rewritten query. No explanations, labels, or quotation marks.
""",
    messy
)

print("\n========== QUERY REWRITING ==========")

print("Original :", messy)
print("Rewritten:", rewritten)

print(
    "Results  :",
    [r[1] for r in vector_search(rewritten, k=2)]
)


# ==========================================
# 9. QUERY EXPANSION
# ==========================================

reply = ask_ai(
    "Write 3 different ways to ask this question, "
    "one per line. No numbering, no extra text.",
    messy
)

versions = [
    re.sub(r"^\s*[-\d.)]+\s*", "", line).strip()
    for line in reply.splitlines()
    if line.strip()
][:3]


# ==========================================
# 10. SEARCH ALL QUERY VARIATIONS
# ==========================================

print("\n========== QUERY EXPANSION ==========")

found = {}

for v in versions:

    print("\nSearch:", v)

    for score, doc_id, text in vector_search(v, k=2):

        found[doc_id] = text


# ==========================================
# 11. MERGED RESULTS
# ==========================================

print("\n========== MERGED RESULTS ==========")

print("Unique document IDs:", list(found.keys()))

for doc_id, text in found.items():

    print(f"\nDocument ID: {doc_id}")
    print("Content:", text)
