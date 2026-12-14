
import os
import re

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

CHAT_MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 2. HANDBOOK DOCUMENTS
# ==========================================

HANDBOOK = [
    {"id": "S1", "text": "Late assignments lose 10% of marks per day."},

    {"id": "S2", "text": "Students must keep 75% attendance to sit the final exam."},

    {"id": "S3", "text": "Students who miss a final exam must submit a medical certificate within 5 working days."},

    {"id": "S4", "text": "A make-up exam is then scheduled by the department."},

    {"id": "S5", "text": "The library opens at 8 AM on weekdays."},
]


# ==========================================
# 3. STOP WORDS
# ==========================================

STOP = {
    "the", "a", "is", "are", "do", "does",
    "i", "my", "to", "of", "at", "on",
    "what", "when", "how", "if", "for", "in"
}


# ==========================================
# 4. TOKENIZATION / CLEANING
# ==========================================

def words(text):

    return {
        w
        for w in re.findall(r"[a-z0-9%]+", text.lower())
        if w not in STOP
    }


# ==========================================
# 5. KEYWORD SEARCH
# ==========================================

def search(question, k=2):

    results = []

    query_words = words(question)

    for chunk in HANDBOOK:

        document_words = words(chunk["text"])

        # Count shared words

        score = len(query_words & document_words)

        results.append((
            score,
            chunk["id"],
            chunk["text"]
        ))

    # Highest score first

    results.sort(reverse=True)

    return results[:k]


# ==========================================
# 6. NOT FOUND MESSAGE
# ==========================================

NOT_FOUND = "I couldn't find this in the provided sources."


# ==========================================
# 7. GENERATE ANSWER
# ==========================================

def generate_answer(question, results):

    if not results or results[0][0] == 0:
        return NOT_FOUND

    context = "\n".join(
        f"{doc_id}: {text}"
        for score, doc_id, text in results
        if score > 0
    )

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=f"""
Question: {question}

Available handbook information:
{context}

Answer the question using ONLY the provided handbook information.

Rules:
- Be clear and concise.
- Do not invent information.
- If the answer is not available, say:
  "{NOT_FOUND}"
""",
        config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    return response.text.strip()


# ==========================================
# 8. EVALUATION TEST SET
# ==========================================

TEST_CASES = [

    {
        "question": "What happens if I miss the final exam?",
        "expected_keywords": [
            "medical certificate",
            "5 working days",
            "make-up exam"
        ]
    },

    {
        "question": "What attendance is required for final exams?",
        "expected_keywords": [
            "75%",
            "attendance"
        ]
    },

    {
        "question": "What is the penalty for late assignments?",
        "expected_keywords": [
            "10%",
            "per day"
        ]
    },

    {
        "question": "When does the library open?",
        "expected_keywords": [
            "8 AM",
            "weekdays"
        ]
    },

    {
        "question": "What is the hostel accommodation fee?",
        "expected_keywords": [
            "hostel fee"
        ]
    }
]


# ==========================================
# 9. ANSWER EVALUATION
# ==========================================

def evaluate_answer(answer, expected_keywords):

    answer_lower = answer.lower()

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in answer_lower
    ]

    score = (
        len(matched) / len(expected_keywords)
    ) * 100

    return score, matched


# ==========================================
# 10. RUN EVALUATION
# ==========================================

print("\n========== RAG EVALUATION ==========")

PASS_MARK = 70

human_review = []

for test in TEST_CASES:

    question = test["question"]

    expected_keywords = test["expected_keywords"]

    # Retrieve documents

    results = search(question, k=3)

    # Generate answer

    answer = generate_answer(question, results)

    # Evaluate answer

    score, matched = evaluate_answer(
        answer,
        expected_keywords
    )

    passed = score >= PASS_MARK

    print("\n-----------------------------------")
    print("Question:", question)
    print("Answer:", answer)

    print("Expected keywords:", expected_keywords)
    print("Matched keywords:", matched)

    print(f"Evaluation Score: {score:.2f}%")

    print("Status:", "PASS" if passed else "REVIEW")

    # Send failed cases for human review

    if not passed:

        human_review.append({
            "question": question,
            "answer": answer,
            "score": score,
            "expected_keywords": expected_keywords,
            "matched_keywords": matched
        })


# ==========================================
# 11. HUMAN REVIEW LIST
# ==========================================

print("\n========== HUMAN REVIEW ==========")

if human_review:

    for item in human_review:

        print("\nQuestion:", item["question"])
        print("Answer:", item["answer"])
        print("Score:", f"{item['score']:.2f}%")
        print("Expected:", item["expected_keywords"])
        print("Matched:", item["matched_keywords"])

else:

    print("All answers passed evaluation!")


# ==========================================
# 12. FINAL EVALUATION SUMMARY
# ==========================================

total = len(TEST_CASES)

failed = len(human_review)

passed = total - failed

print("\n========== FINAL SUMMARY ==========")

print("Total questions:", total)
print("Passed:", passed)
print("Failed:", failed)

print(
    "Pass rate:",
    f"{(passed / total) * 100:.2f}%"
)
