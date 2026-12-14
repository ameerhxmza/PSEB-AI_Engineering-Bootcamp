
import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ---------------------------------
# 1. Gemini connection
# ---------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"


# ---------------------------------
# 2. Sample documents
# ---------------------------------

DOCS = [
    {"id": 1, "text": "Refunds are given within 14 days for damaged items."},
    {"id": 2, "text": "Customers can return defective products within two weeks."},
    {"id": 3, "text": "Our delivery usually takes three to five business days."}
]


# ---------------------------------
# 3. Tokenization - Break words into individual tokens
# ---------------------------------

def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


# ---------------------------------
# 4. Embedding function
# ---------------------------------

def embed(text):

    response = client.models.embed_content(

        model=EMBED_MODEL,

        contents=text,

        config=types.EmbedContentConfig(

            task_type="RETRIEVAL_DOCUMENT"

        )

    )

    return response.embeddings[0].values


# ---------------------------------
# 5. Input text
# ---------------------------------

text = "Refunds are given within 14 days for damaged items."


# ---------------------------------
# 6. SPARSE VECTOR
# ---------------------------------

vocab = sorted({
    word
    for d in DOCS
    for word in tokenize(d["text"])
}) + [f"word{i}" for i in range(1000)]

vocab = vocab[:1000]

sparse = [
    tokenize(text).count(word)
    for word in vocab
]

print("SPARSE VECTOR")
print("Length:", len(sparse))
print("Zeros:", sparse.count(0))
print("Non-zero:", sum(1 for x in sparse if x != 0))


# ---------------------------------
# 7. DENSE VECTOR
# ---------------------------------

dense = embed(text)

print("\nDENSE VECTOR")
print("Length:", len(dense))
print("Zeros:", sum(1 for x in dense if x == 0))
print("Non-zero:", sum(1 for x in dense if x != 0))


# ---------------------------------
# 8. Display first 10 values
# ---------------------------------

print("\nSPARSE FIRST 10:")
print(sparse[:10])

print("\nDENSE FIRST 10:")
print(dense[:10])
