from openai import OpenAI
from dotenv import load_dotenv
import json, os, csv, math
from datetime import datetime

load_dotenv()

client = OpenAI(
    base_url=os.getenv("GROQ_API_BASE_URL"),
    api_key=os.getenv("GROQ_API_KEY")
)

MODEL = "openai/gpt-oss-120b"

MEMORY_FILE = "7.CFO-FinancialAgent-content.txt"
DATA_FILE = "7.CFO-FinancialAgent-data.json"


# ==========================================
# 1. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are an intelligent Personal CFO Agent.

You help users manage personal and business finances.

You can:
1. Record income and expenses.
2. Analyze expenses.
3. Create monthly budgets.
4. Calculate loan installments.
5. Calculate profit and loss.
6. Forecast cash flow.
7. Generate financial reports.
8. Analyze investment portfolios.
9. Import bank transactions from CSV files.

IMPORTANT RULES:
- Use Python tools for financial calculations.
- Never invent financial records.
- Never claim a transaction was saved unless a tool confirms it.
- Use PKR as the default currency.
- Ask for missing information before executing a tool.
- Clearly explain calculation results.
"""


# ==========================================
# 2. FINANCIAL DATABASE
# ==========================================

def load_data():

    if not os.path.exists(DATA_FILE):
        return {
            "transactions": [],
            "budgets": [],
            "investments": []
        }

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_data(data):

    with open(DATA_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


# ==========================================
# 3. CONVERSATION MEMORY
# ==========================================

def load_memory():

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    with open(MEMORY_FILE, "a+", encoding="utf-8") as file:
        file.seek(0)

        for line in file:
            if line.strip():
                messages.append(json.loads(line))

    return messages


def save_memory(message):

    with open(MEMORY_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(message) + "\n")


# ==========================================
# 4. EXPENSE AND INCOME TRACKING
# ==========================================

def add_transaction(amount, category, transaction_type, description):

    if amount <= 0:
        return {"error": "Amount must be greater than zero."}

    if transaction_type not in ["income", "expense"]:
        return {"error": "Type must be income or expense."}

    data = load_data()

    transaction = {
        "id": len(data["transactions"]) + 1,
        "date": datetime.now().strftime("%Y-%m-%d"),
        "amount": amount,
        "category": category,
        "type": transaction_type,
        "description": description
    }

    data["transactions"].append(transaction)
    save_data(data)

    return {
        "success": True,
        "message": "Transaction saved successfully.",
        "transaction": transaction
    }


def calculate_expenses(category=None):

    data = load_data()

    transactions = [
        t for t in data["transactions"]
        if t["type"] == "expense"
        and (category is None or t["category"].lower() == category.lower())
    ]

    total = sum(t["amount"] for t in transactions)

    return {
        "total_expenses": total,
        "category": category or "All categories",
        "transactions": transactions
    }


# ==========================================
# 5. BUDGET GENERATION
# ==========================================

def create_budget(monthly_income, allocations):

    if monthly_income <= 0:
        return {"error": "Monthly income must be positive."}

    if not isinstance(allocations, dict) or not allocations:
        return {"error": "Provide at least one budget category."}

    if any(not isinstance(v, (int, float)) or v < 0
           for v in allocations.values()):
        return {"error": "Budget allocations must be non-negative numbers."}

    total_allocated = sum(allocations.values())

    if total_allocated > monthly_income:
        return {
            "error": "Your budget allocations exceed your monthly income.",
            "monthly_income": monthly_income,
            "total_allocated": total_allocated
        }

    budget = {
        "monthly_income": monthly_income,
        "allocations": allocations,
        "remaining": monthly_income - total_allocated
    }

    data = load_data()
    data["budgets"].append(budget)
    save_data(data)

    return budget


# ==========================================
# 6. LOAN / EMI CALCULATOR
# ==========================================

def calculate_loan(principal, annual_interest_rate, years):

    if principal <= 0 or years <= 0 or annual_interest_rate < 0:
        return {"error": "Invalid loan parameters."}

    monthly_rate = annual_interest_rate / 100 / 12
    months = years * 12

    if monthly_rate == 0:
        emi = principal / months
    else:
        emi = (
            principal * monthly_rate *
            (1 + monthly_rate) ** months
        ) / (
            (1 + monthly_rate) ** months - 1
        )

    total_payment = emi * months

    return {
        "principal": round(principal, 2),
        "monthly_emi": round(emi, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_payment - principal, 2)
    }


# ==========================================
# 7. PROFIT AND LOSS ANALYSIS
# ==========================================

def profit_loss(month=None):

    data = load_data()
    transactions = data["transactions"]

    if month:
        transactions = [
            t for t in transactions
            if t["date"].startswith(month)
        ]

    income = sum(
        t["amount"] for t in transactions
        if t["type"] == "income"
    )

    expenses = sum(
        t["amount"] for t in transactions
        if t["type"] == "expense"
    )

    return {
        "period": month or "All time",
        "total_income": income,
        "total_expenses": expenses,
        "net_profit": income - expenses
    }


# ==========================================
# 8. CASH FLOW FORECAST
# ==========================================

def analyze_cashflow(months=3):

    if not isinstance(months, int) or not 1 <= months <= 60:
        return {"error": "Months must be between 1 and 60."}

    result = profit_loss()

    monthly_income = result["total_income"]
    monthly_expenses = result["total_expenses"]

    data = load_data()

    # Calculate average monthly income and expenses
    if data["transactions"]:

        dates = [
            datetime.strptime(t["date"], "%Y-%m-%d")
            for t in data["transactions"]
        ]

        first_date = min(dates)
        last_date = max(dates)

        month_count = (
            (last_date.year - first_date.year) * 12
            + last_date.month - first_date.month + 1
        )

    else:
        month_count = 1

    avg_income = monthly_income / month_count
    avg_expenses = monthly_expenses / month_count

    monthly_net = avg_income - avg_expenses

    return {
        "forecast_months": months,
        "average_monthly_income": round(avg_income, 2),
        "average_monthly_expenses": round(avg_expenses, 2),
        "projected_monthly_net_cashflow": round(monthly_net, 2),
        "projected_total_net_cashflow": round(monthly_net * months, 2),
        "assumption": "Historical average continues unchanged."
    }


# ==========================================
# 9. INVESTMENT PORTFOLIO
# ==========================================

def add_investment(asset, units, purchase_price, current_price):

    if units <= 0 or purchase_price < 0 or current_price < 0:
        return {"error": "Invalid investment values."}

    data = load_data()

    investment = {
        "asset": asset,
        "units": units,
        "purchase_price": purchase_price,
        "current_price": current_price
    }

    data["investments"].append(investment)
    save_data(data)

    return {
        "success": True,
        "message": "Investment saved successfully.",
        "investment": investment
    }


def analyze_portfolio():

    data = load_data()

    investments = data["investments"]

    total_invested = sum(
        i["units"] * i["purchase_price"]
        for i in investments
    )

    current_value = sum(
        i["units"] * i["current_price"]
        for i in investments
    )

    profit = current_value - total_invested

    return {
        "total_invested": round(total_invested, 2),
        "current_value": round(current_value, 2),
        "profit_or_loss": round(profit, 2),
        "return_percentage": round(
            profit / total_invested * 100, 2
        ) if total_invested else 0
    }


# ==========================================
# 10. FINANCIAL REPORT GENERATION
# ==========================================

def generate_report():

    data = load_data()

    report = {
        "generated_at": datetime.now().isoformat(),
        "profit_loss": profit_loss(),
        "expenses": calculate_expenses(),
        "portfolio": analyze_portfolio(),
        "transactions": data["transactions"],
        "budgets": data["budgets"]
    }

    os.makedirs("reports", exist_ok=True)

    filename = datetime.now().strftime(
        "reports/cfo_report_%Y%m%d_%H%M%S.json"
    )

    with open(filename, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return {
        "success": True,
        "message": "Financial report generated.",
        "filename": filename,
        "report": report
    }


# ==========================================
# 11. BANK STATEMENT CSV IMPORT
# ==========================================

def import_bank_csv(filepath):

    if not os.path.isfile(filepath):
        return {"error": "CSV file not found."}

    imported = 0

    data = load_data()

    try:
        with open(filepath, "r", encoding="utf-8-sig", newline="") as file:

            reader = csv.DictReader(file)

            required = {"date", "description", "amount", "type"}

            if not required.issubset(set(reader.fieldnames or [])):
                return {
                    "error": "CSV must contain date, description, amount, type columns."
                }

            for row in reader:

                amount = float(row["amount"])

                if amount <= 0 or row["type"].lower() not in ["income", "expense"]:
                    continue

                transaction = {
                    "id": len(data["transactions"]) + 1,
                    "date": datetime.strptime(
                        row["date"], "%Y-%m-%d"
                    ).strftime("%Y-%m-%d"),
                    "amount": amount,
                    "category": "Imported",
                    "type": row["type"].lower(),
                    "description": row["description"]
                }

                data["transactions"].append(transaction)
                imported += 1

        save_data(data)

        return {
            "success": True,
            "imported_transactions": imported
        }

    except (ValueError, KeyError) as error:
        return {"error": str(error)}


# ==========================================
# 12. TOOL DEFINITIONS
# ==========================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_transaction",
            "description": "Record an income or expense transaction.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "category": {"type": "string"},
                    "transaction_type": {
                        "type": "string",
                        "enum": ["income", "expense"]
                    },
                    "description": {"type": "string"}
                },
                "required": [
                    "amount", "category",
                    "transaction_type", "description"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_expenses",
            "description": "Calculate total expenses, optionally by category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_budget",
            "description": "Create and save a monthly budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "monthly_income": {"type": "number"},
                    "allocations": {
                        "type": "object",
                        "additionalProperties": {"type": "number"}
                    }
                },
                "required": ["monthly_income", "allocations"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_loan",
            "description": "Calculate monthly loan EMI and total interest.",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {"type": "number"},
                    "annual_interest_rate": {"type": "number"},
                    "years": {"type": "integer"}
                },
                "required": [
                    "principal", "annual_interest_rate", "years"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "profit_loss",
            "description": "Calculate income, expenses and net profit. Month format YYYY-MM.",
            "parameters": {
                "type": "object",
                "properties": {
                    "month": {"type": "string"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_cashflow",
            "description": "Forecast future cash flow using historical monthly averages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "months": {"type": "integer"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_investment",
            "description": "Save an investment holding.",
            "parameters": {
                "type": "object",
                "properties": {
                    "asset": {"type": "string"},
                    "units": {"type": "number"},
                    "purchase_price": {"type": "number"},
                    "current_price": {"type": "number"}
                },
                "required": [
                    "asset", "units",
                    "purchase_price", "current_price"
                ]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_portfolio",
            "description": "Analyze all saved investment holdings and calculate returns.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "generate_report",
            "description": "Generate and save a financial report.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "import_bank_csv",
            "description": "Import transactions from a local CSV file with date, description, amount and type columns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string"}
                },
                "required": ["filepath"]
            }
        }
    }
]


# ==========================================
# 13. TOOL EXECUTION
# ==========================================

FUNCTIONS = {
    "add_transaction": add_transaction,
    "calculate_expenses": calculate_expenses,
    "create_budget": create_budget,
    "calculate_loan": calculate_loan,
    "profit_loss": profit_loss,
    "analyze_cashflow": analyze_cashflow,
    "add_investment": add_investment,
    "analyze_portfolio": analyze_portfolio,
    "generate_report": generate_report,
    "import_bank_csv": import_bank_csv
}


def execute_tool(tool_call):

    function_name = tool_call.function.name
    arguments = json.loads(tool_call.function.arguments)

    if function_name not in FUNCTIONS:
        return {"error": "Unknown tool."}

    try:
        result = FUNCTIONS[function_name](**arguments)
        return result

    except Exception as error:
        return {"error": str(error)}


# ==========================================
# 14. CFO AGENT
# ==========================================

def cfo_agent():

    messages = load_memory()

    print("Personal CFO Agent Started!")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        user_message = {
            "role": "user",
            "content": user_input
        }

        messages.append(user_message)
        save_memory(user_message)

        while True:

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0
            )

            assistant_message = response.choices[0].message

            # No tool requested
            if not assistant_message.tool_calls:

                answer = assistant_message.content or ""

                final_message = {
                    "role": "assistant",
                    "content": answer
                }

                messages.append(final_message)
                save_memory(final_message)

                print("\nCFO Agent:", answer, "\n")
                break

            # Store assistant tool-call message
            messages.append(assistant_message.model_dump(exclude_none=True))

            # Execute requested tools
            for tool_call in assistant_message.tool_calls:

                result = execute_tool(tool_call)

                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result)
                }

                messages.append(tool_message)

            # Ask LLM to interpret tool results


if __name__ == "__main__":
    cfo_agent()