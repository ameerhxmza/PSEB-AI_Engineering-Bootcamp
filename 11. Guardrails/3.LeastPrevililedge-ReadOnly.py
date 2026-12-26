# This example demonstrates Read-Only Database Access for AI Agents.

# Imagine you have an AI analyst agent that can read student grades but must never modify or delete them.

# Let's simplify the code and add comments.


import sqlite3


# 1. Create an in-memory database
db = sqlite3.connect(":memory:")


# 2. Create a table
db.execute("""
CREATE TABLE grades (
    student TEXT,
    score INT
)
""")


# 3. Insert student records
db.executemany(
    "INSERT INTO grades VALUES (?, ?)",
    [
        ("Ali", 81),
        ("Sara", 92)
    ]
)


# 4. Function for the AI analyst
def analyst_query(sql):

    # Make database read-only
    db.execute("PRAGMA query_only = ON")

    try:

        # Execute SQL query
        result = db.execute(sql).fetchall()

        return result

    except sqlite3.OperationalError as e:

        return f"ACCESS DENIED: {e}"

    finally:

        # Restore normal database mode
        db.execute("PRAGMA query_only = OFF")


# 5. Test 1: Read student records
print("TEST 1: Read data")

print(
    analyst_query(
        "SELECT student, score FROM grades WHERE score > 85"
    )
)


# 6. Test 2: Try deleting records
print("\nTEST 2: Delete data")

print(
    analyst_query(
        "DELETE FROM grades"
    )
)


# 7. Test 3: Count student records
print("\nTEST 3: Count records")

print(
    analyst_query(
        "SELECT COUNT(*) FROM grades"
    )
)