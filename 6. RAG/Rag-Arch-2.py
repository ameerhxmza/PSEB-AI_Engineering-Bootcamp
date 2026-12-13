import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY was not found. Add it to your .env file.")

client = genai.Client(api_key=api_key)
MODEL = "gemini-3.5-flash-lite"

documents = [
    "The library opens at 8 AM.",
    "The canteen serves lunch at 1 PM.",
    "The bus leaves at 7:30 AM.",
]


def retrieve(question):
    question_words = set(question.lower().split())
    best_document = ""
    best_score = 0

    for document in documents:
        document_words = set(document.lower().split())
        score = len(question_words & document_words)
        if score > best_score:
            best_document = document
            best_score = score

    return best_document


question = "What is your name?"
found = retrieve(question)

if not found:
    print("No relevant document found.")
else:
    prompt = (
        "Answer the question using only the supplied source. "
        "If the source does not contain the answer, say so.\n\n"
        f"Source: {found}\n"
        f"Question: {question}"
    )
    response = client.models.generate_content(model=MODEL, contents=prompt)
    print(f"Retrieved document: {found}")
    print(f"AI generated answer: {response.text}")
