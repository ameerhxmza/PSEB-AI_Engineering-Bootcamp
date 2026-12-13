import csv
import json


# ==================================================
# STEP 1: CREATE THREE DIFFERENT DOCUMENT FORMATS
# ==================================================

# Create TXT file
with open("rules.txt", "w") as f:
    f.write(
        "Students must wear uniform from Monday to Thursday."
    )


# Create CSV file
with open("fees.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(["class", "fee"])
    writer.writerow(["Grade 1", "6000"])
    writer.writerow(["Grade 5", "8000"])


# Create JSON file
with open("faq.json", "w") as f:

    json.dump(
        {
            "question": "Is there a bus?",
            "answer": "Yes, it leaves at 7:30 AM."
        },
        f,
        indent=4
    )


print("Files created successfully!")


# ==================================================
# STEP 2: PARSE TXT FILE
# ==================================================

print("\n========== TXT PARSING ==========")

with open("rules.txt", "r") as f:

    txt_text = f.read()

print("TXT:", txt_text)


# ==================================================
# STEP 3: PARSE CSV FILE
# Convert each row into a sentence
# ==================================================

print("\n========== CSV PARSING ==========")

csv_texts = []

with open("fees.csv", "r") as f:

    reader = csv.DictReader(f)

    for row in reader:

        sentence = (
            row["class"]
            + " fee is PKR "
            + row["fee"]
            + "."
        )

        csv_texts.append(sentence)

print("CSV:", csv_texts)


# ==================================================
# STEP 4: PARSE JSON FILE
# ==================================================

print("\n========== JSON PARSING ==========")

with open("faq.json", "r") as f:

    data = json.load(f)

json_text = (
    "Q: "
    + data["question"]
    + " A: "
    + data["answer"]
)

print("JSON:", json_text)


# ==================================================
# STEP 5: COMBINE ALL PARSED DOCUMENTS
# ==================================================

print("\n========== COMBINED DOCUMENTS ==========")

documents = []

# Add TXT content
documents.append(txt_text)

# Add CSV sentences
documents.extend(csv_texts)

# Add JSON content
documents.append(json_text)

for i, document in enumerate(documents, start=1):

    print(f"\nDocument {i}:")
    print(document)


# ==================================================
# STEP 6: BASIC DOCUMENT INFORMATION
# ==================================================

print("\n========== DOCUMENT SUMMARY ==========")

print("Total documents:", len(documents))

for i, document in enumerate(documents, start=1):

    word_count = len(document.split())

    print(
        f"Document {i}: {word_count} words"
    )


# ==================================================
# STEP 7: SAVE PARSED DOCUMENTS
# Ready for the next RAG step
# ==================================================

with open("parsed_documents.json", "w") as f:

    json.dump(
        documents,
        f,
        indent=4
    )

print("\nParsed documents saved to parsed_documents.json")