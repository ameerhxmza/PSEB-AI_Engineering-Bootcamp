
import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY was not found.")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"


# --------------------------------------------------
# 1. CREATE FILES
# --------------------------------------------------

DATA_DIR = Path("documents")
DATA_DIR.mkdir(exist_ok=True)

# TXT
with open(DATA_DIR / "rules.txt", "w", encoding="utf-8") as f:
    f.write("Student must wear uniform from Monday to Friday.")

# CSV
with open(DATA_DIR / "fees.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["class", "fee"])
    writer.writerow(["Grade 1", "6000"])
    writer.writerow(["Grade 2", "8000"])

# JSON
with open(DATA_DIR / "faq.json", "w", encoding="utf-8") as f:
    json.dump({
        "question": "Is there a bus?",
        "answer": "Yes it leaves at 7:30 AM"
    }, f, indent=4)


# --------------------------------------------------
# 2. READ FILE CONTENT
# --------------------------------------------------

def read_document(file_path):

    extension = file_path.suffix.lower()

    if extension == ".txt":
        return file_path.read_text(encoding="utf-8")

    elif extension == ".csv":
        content = []

        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)

            for row in reader:
                content.append(str(row))

        return "\n".join(content)

    elif extension == ".json":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return json.dumps(data, indent=2)

    return None


# --------------------------------------------------
# 3. LOAD ALL DOCUMENTS AUTOMATICALLY
# --------------------------------------------------

def load_documents():

    documents = []

    for file_path in DATA_DIR.iterdir():

        if file_path.suffix.lower() not in [".txt", ".csv", ".json"]:
            continue

        content = read_document(file_path)

        if content:
            documents.append({
                "filename": file_path.name,
                "content": content
            })

    return documents


# --------------------------------------------------
# 4. RETRIEVE RELEVANT DOCUMENT CONTENT
# --------------------------------------------------

def retrieve(question, documents):

    question_words = set(question.lower().split())

    results = []

    for document in documents:

        document_words = set(
            document["content"].lower().split()
        )

        score = len(question_words & document_words)

        if score > 0:
            results.append({
                "filename": document["filename"],
                "content": document["content"],
                "score": score
            })

    # Sort by relevance score
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results


# --------------------------------------------------
# 5. GENERATE ANSWER USING GEMINI
# --------------------------------------------------

def ask_question(question):

    documents = load_documents()

    results = retrieve(question, documents)

    if not results:
        print("No relevant document found.")
        return

    # Get top 3 relevant documents
    context = "\n\n".join(
        f"Source: {doc['filename']}\n{doc['content']}"
        for doc in results[:3]
    )

    prompt = f"""
You are an AI assistant answering questions using retrieved documents.

Instructions:
- Answer using only the supplied context.
- Do not invent information.
- If the answer is not available in the context, say:
  "The provided documents do not contain this information."

Retrieved Context:
{context}

User Question:
{question}

Answer:
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    print("\nRetrieved Documents:")

    for doc in results[:3]:
        print(f"- {doc['filename']} (Score: {doc['score']})")

    print("\nAI Answer:")
    print(response.text)


# --------------------------------------------------
# 6. TEST
# --------------------------------------------------

question = "What is the school uniform policy?"

ask_question(question)

