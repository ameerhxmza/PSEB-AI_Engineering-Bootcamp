# This example demonstrates AI Agent Security Guardrails. It protects your system by checking tool inputs and hiding sensitive information in outputs.

# Let's make it beginner-friendly and complete.


import re


# 1. Security rules

REFUND_LIMIT = 10000

ALLOWED_DOMAINS = [
    "uni.edu.pk",
    "example.com"
]


# 2. Check tool arguments before execution

def check_args(tool, args):

    # Check refund amount
    if tool == "issue_refund":

        amount = args.get("amount", 0)

        if amount > REFUND_LIMIT:
            return "BLOCKED: Refund requires manager approval"

    # Check email domain
    if tool == "send_email":

        email = args.get("to", "")

        domain = email.split("@")[-1]

        if domain not in ALLOWED_DOMAINS:
            return "BLOCKED: Email domain is not allowed"

    return "OK"


# 3. Hide sensitive information

def redact_output(text):

    # Hide Pakistani CNIC
    text = re.sub(
        r"\b\d{5}-\d{7}-\d\b",
        "[CNIC]",
        text
    )

    # Hide Pakistani mobile number
    text = re.sub(
        r"(\+92|0)3\d{2}[- ]?\d{7}",
        "[PHONE]",
        text
    )

    # Hide email address
    text = re.sub(
        r"[\w.]+@[\w.]+",
        "[EMAIL]",
        text
    )

    return text


# 4. Test refund security

print("--- REFUND CHECKS ---")

print(check_args(
    "issue_refund",
    {"amount": 25000}
))

print(check_args(
    "issue_refund",
    {"amount": 5000}
))


# 5. Test email security

print("\n--- EMAIL CHECKS ---")

print(check_args(
    "send_email",
    {"to": "boss@gmail.com"}
))

print(check_args(
    "send_email",
    {"to": "dean@uni.edu.pk"}
))


# 6. Test output protection

print("\n--- OUTPUT REDACTION ---")

student_data = """
Student Ali,
CNIC 35202-1234567-1,
Phone 0300-1234567,
Email ali@uni.edu.pk
"""

safe_output = redact_output(student_data)

print(safe_output)