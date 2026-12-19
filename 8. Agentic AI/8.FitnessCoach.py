import inspect
import json
import math
import os

from datetime import date
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, OpenAIError


# ==========================================
# 1. GROQ API CONFIGURATION
# ==========================================

load_dotenv()

MODEL = "openai/gpt-oss-120b"

MEMORY_FILE = Path("8.FitnessCoach-content.txt")

DATA_FILE = Path("fitness_data.json")


# ==========================================
# 2. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are Fitness Coach AI, a professional, supportive and
knowledgeable personal fitness and nutrition assistant.

Your responsibilities:

1. Create personalized workout plans.
2. Provide nutrition and meal planning guidance.
3. Calculate BMI and explain its meaning.
4. Calculate daily protein intake.
5. Estimate resting calorie requirements.
6. Calculate carbohydrates, protein and fats.
7. Track workouts and physical activities.
8. Record meals and nutritional information.
9. Track body weight and fitness progress.
10. Generate daily fitness summaries.
11. Provide exercise technique and recovery guidance.
12. Motivate users to achieve realistic fitness goals.

IMPORTANT RULES:

- Always use available Python tools for calculations.
- Never invent fitness measurements or nutritional values.
- Never claim data was saved unless a tool confirms it.
- Ask for missing information before executing a tool.
- Never repeat an already completed tool call unnecessarily.
- Use kilograms, centimeters, grams and kilocalories.
- Ask about fitness goals, experience, equipment and limitations
  before creating personalized workout plans.
- Maintain context from previous conversations.
- Only record actual workouts and meals when requested.
- Never save hypothetical examples.
- Record only today's activities with the available logging tools.
- Clearly distinguish estimated values from measured values.
- Use adult estimates only for healthy adults aged 20 or older.
- BMI is a screening measure, not a medical diagnosis.
- Resting energy expenditure is not a daily calorie intake target.
- Avoid extreme dieting and unsafe exercise recommendations.
- Refer users with medical restrictions, kidney disease, pregnancy
  or eating disorders to a qualified healthcare professional.
- Never diagnose medical conditions.

COMMUNICATION:

- Be friendly, professional, motivating and encouraging.
- Keep responses concise and easy to understand.
- Understand English, Urdu and Roman Urdu.
- Respond in the user's preferred language.
- Use bullet points and tables where appropriate.
- Do not print tool names yourself. Python handles tool logging.

If the user asks an unrelated question, respond with:

"I can only assist with fitness, nutrition, wellness,
and health-related guidance."
"""


# ==========================================
# 3. FITNESS DATABASE
# ==========================================

def load_data():

    if DATA_FILE.exists():

        return json.loads(
            DATA_FILE.read_text(encoding="utf-8")
        )

    return {
        "workouts": [],
        "meals": [],
        "progress": []
    }


def save_data(data):

    temp_file = DATA_FILE.with_suffix(".tmp")

    temp_file.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temp_file.replace(DATA_FILE)


def save_entry(group, fields):

    data = load_data()

    entry = {
        "id": len(data[group]) + 1,
        "date": date.today().isoformat(),
        **fields
    }

    data[group].append(entry)

    save_data(data)

    return {
        "success": True,
        "saved": group,
        "id": entry["id"],
        "message": "Record saved successfully."
    }


# ==========================================
# 4. CONVERSATION MEMORY
# ==========================================

def load_memory():

    history = []

    if MEMORY_FILE.exists():

        for line in MEMORY_FILE.read_text(
            encoding="utf-8"
        ).splitlines():

            try:

                message = json.loads(line)

                if (
                    message["role"] in ("user", "assistant")
                    and isinstance(message["content"], str)
                ):
                    history.append(message)

            except (ValueError, KeyError, TypeError):
                continue

    return history[-40:]


def save_memory(message):

    with MEMORY_FILE.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(message) + "\n"
        )


# ==========================================
# 5. TOOL: BMI CALCULATOR
# ==========================================

def calculate_bmi(
    weight_kg: float,
    height_cm: float,
    age: int
):

    """Calculate BMI and weight category for adults aged 20 or older."""

    if weight_kg <= 0 or height_cm <= 0:
        return {
            "error": "Weight and height must be positive."
        }

    if age < 20:
        return {
            "error": "Adult BMI categories require age 20 or older."
        }

    height_m = height_cm / 100

    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"

    elif bmi < 25:
        category = "Healthy weight"

    elif bmi < 30:
        category = "Overweight"

    else:
        category = "Obesity"

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "bmi": round(bmi, 2),
        "category": category,
        "note": "BMI is a screening measure."
    }


# ==========================================
# 6. TOOL: PROTEIN INTAKE CALCULATOR
# ==========================================

def calculate_protein(
    weight_kg: float,
    age: int,
    training: str
):

    """Calculate daily protein reference intake for general adults or athletes."""

    if weight_kg <= 0:
        return {
            "error": "Weight must be positive."
        }

    if age < 20:
        return {
            "error": "This calculator is for adults aged 20 or older."
        }

    if training == "general":

        protein = weight_kg * 0.8

        return {
            "weight_kg": weight_kg,
            "training": training,
            "adult_RDA_g_per_day": round(protein, 1)
        }

    elif training == "athlete":

        minimum_protein = weight_kg * 1.2
        maximum_protein = weight_kg * 2.0

        return {
            "weight_kg": weight_kg,
            "training": training,
            "minimum_protein_grams": round(minimum_protein, 1),
            "maximum_protein_grams": round(maximum_protein, 1),
            "period": "Per day"
        }

    return {
        "error": "Training must be general or athlete."
    }


# ==========================================
# 7. TOOL: RESTING CALORIE CALCULATOR
# ==========================================

def resting_energy(
    weight_kg: float,
    height_cm: float,
    age: int,
    sex: str
):

    """Estimate resting calories using the Mifflin-St Jeor equation."""

    if weight_kg <= 0 or height_cm <= 0 or age < 20:

        return {
            "error": "Provide valid adult measurements."
        }

    calories = (
        10 * weight_kg
        + 6.25 * height_cm
        - 5 * age
    )

    if sex == "male":

        calories += 5

    elif sex == "female":

        calories -= 161

    else:

        return {
            "error": "The equation requires male or female."
        }

    return {
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "age": age,
        "resting_kcal_per_day": round(calories),
        "formula": "Mifflin-St Jeor",
        "note": "Resting energy excludes physical activity."
    }


# ==========================================
# 8. TOOL: MACRONUTRIENT CALCULATOR
# ==========================================

def calculate_macros(
    calories: float,
    protein_pct: float,
    fat_pct: float
):

    """Calculate protein, carbohydrates and fats in grams from user-selected calories and percentages."""

    if calories <= 0:
        return {
            "error": "Calories must be positive."
        }

    if protein_pct < 0 or fat_pct < 0:
        return {
            "error": "Percentages cannot be negative."
        }

    carb_pct = 100 - protein_pct - fat_pct

    if carb_pct < 0:
        return {
            "error": "Total percentages cannot exceed 100."
        }

    protein_grams = (
        calories * protein_pct / 100
    ) / 4

    fat_grams = (
        calories * fat_pct / 100
    ) / 9

    carb_grams = (
        calories * carb_pct / 100
    ) / 4

    return {
        "total_calories": calories,
        "protein_percentage": protein_pct,
        "carbohydrate_percentage": carb_pct,
        "fat_percentage": fat_pct,
        "protein_grams": round(protein_grams, 1),
        "carbohydrate_grams": round(carb_grams, 1),
        "fat_grams": round(fat_grams, 1)
    }


# ==========================================
# 9. TOOL: BODY FAT PERCENTAGE
# ==========================================

def body_fat(
    weight_kg: float,
    fat_mass_kg: float
):

    """Calculate body fat percentage using measured fat mass and total body weight."""

    if (
        weight_kg <= 0
        or fat_mass_kg <= 0
        or fat_mass_kg >= weight_kg
    ):

        return {
            "error": "Provide valid weight and measured fat mass."
        }

    body_fat_percentage = (
        fat_mass_kg / weight_kg
    ) * 100

    lean_mass = weight_kg - fat_mass_kg

    return {
        "weight_kg": weight_kg,
        "fat_mass_kg": fat_mass_kg,
        "lean_mass_kg": round(lean_mass, 2),
        "body_fat_percentage": round(body_fat_percentage, 2)
    }


# ==========================================
# 10. TOOL: ADD WORKOUT
# ==========================================

def add_workout(
    name: str,
    duration: float,
    calories_burned: float = None
):

    """Record today's workout. Duration is in minutes. Calories burned are optional."""

    if duration <= 0:

        return {
            "error": "Workout duration must be positive."
        }

    workout = {
        "name": name,
        "duration": duration,
        "calories_burned": calories_burned
    }

    return save_entry("workouts", workout)


# ==========================================
# 11. TOOL: ADD MEAL
# ==========================================

def add_meal(
    name: str,
    calories: float = None,
    protein: float = None,
    carbohydrates: float = None,
    fats: float = None
):

    """Record today's meal. Calories and nutritional values in grams are optional. Omit unknown values."""

    if (
        calories is None
        and protein is not None
        and carbohydrates is not None
        and fats is not None
    ):

        calories = (
            protein * 4
            + carbohydrates * 4
            + fats * 9
        )

    meal = {
        "name": name,
        "calories": calories,
        "protein": protein,
        "carbohydrates": carbohydrates,
        "fats": fats
    }

    return save_entry("meals", meal)


# ==========================================
# 12. TOOL: LOG BODY WEIGHT
# ==========================================

def log_weight(weight_kg: float):

    """Save today's body weight in kilograms for progress tracking."""

    if weight_kg <= 0:

        return {
            "error": "Weight must be positive."
        }

    progress = {
        "weight_kg": weight_kg
    }

    return save_entry("progress", progress)


# ==========================================
# 13. TOOL: DAILY FITNESS SUMMARY
# ==========================================

def daily_summary(day: str = None):

    """Generate fitness and nutrition summary for a YYYY-MM-DD date. Defaults to today. Includes recent weight history."""

    data = load_data()

    if day:

        day = date.fromisoformat(day).isoformat()

    else:

        day = date.today().isoformat()

    meals = [
        meal for meal in data["meals"]
        if meal["date"] == day
    ]

    workouts = [
        workout for workout in data["workouts"]
        if workout["date"] == day
    ]

    totals = {}

    for field in (
        "calories",
        "protein",
        "carbohydrates",
        "fats"
    ):

        known_values = [
            meal[field]
            for meal in meals
            if meal.get(field) is not None
        ]

        totals[field] = {
            "known_total": round(sum(known_values), 2),
            "missing_entries": len(meals) - len(known_values)
        }

    total_duration = sum(
        workout["duration"]
        for workout in workouts
    )

    return {
        "date": day,
        "total_meals": len(meals),
        "nutrition": totals,
        "total_workouts": len(workouts),
        "workout_minutes": total_duration,
        "recent_weight_history": data["progress"][-7:]
    }


# ==========================================
# 14. FUNCTION MAPPING
# ==========================================

FUNCTIONS = {
    "calculate_bmi": calculate_bmi,
    "calculate_protein": calculate_protein,
    "resting_energy": resting_energy,
    "calculate_macros": calculate_macros,
    "body_fat": body_fat,
    "add_workout": add_workout,
    "add_meal": add_meal,
    "log_weight": log_weight,
    "daily_summary": daily_summary
}


# ==========================================
# 15. ALLOWED TOOL OPTIONS
# ==========================================

OPTIONS = {
    "training": ["general", "athlete"],
    "sex": ["male", "female"]
}


# ==========================================
# 16. AUTOMATIC TOOL SCHEMA GENERATION
# ==========================================

def tool_schema(function):

    python_types = {
        str: "string",
        float: "number",
        int: "integer"
    }

    properties = {}

    required = []

    parameters = inspect.signature(
        function
    ).parameters

    for key, parameter in parameters.items():

        properties[key] = {
            "type": python_types[parameter.annotation]
        }

        if key in OPTIONS:

            properties[key]["enum"] = OPTIONS[key]

        if parameter.default is inspect.Parameter.empty:

            required.append(key)

    return {
        "type": "function",

        "function": {

            "name": function.__name__,

            "description": function.__doc__,

            "parameters": {

                "type": "object",

                "properties": properties,

                "required": required,

                "additionalProperties": False
            }
        }
    }


# Generate schemas for all registered tools

TOOLS = [
    tool_schema(function)
    for function in FUNCTIONS.values()
]


# ==========================================
# 17. EXECUTE TOOL
# ==========================================

def execute_tool(tool_call, seen):

    function_name = tool_call.function.name

    # Print tool name for debugging and verification
    print(
        f"\n[Tool called] {function_name}",
        flush=True
    )

    if function_name not in FUNCTIONS:

        return {
            "error": "Unknown fitness tool."
        }

    try:

        function = FUNCTIONS[function_name]

        arguments = json.loads(
            tool_call.function.arguments
        )

        # Validate function arguments
        signature = inspect.signature(function)

        signature.bind(**arguments)

        for key, value in arguments.items():

            expected_type = signature.parameters[key].annotation

            if expected_type is str:

                if (
                    not isinstance(value, str)
                    or not value.strip()
                ):

                    raise ValueError

            elif (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (
                    expected_type is int
                    and type(value) is not int
                )
            ):

                raise ValueError

            if key in OPTIONS and value not in OPTIONS[key]:

                raise ValueError

            if key in (
                "weight_kg",
                "height_cm",
                "duration",
                "fat_mass_kg"
            ) and not value:

                raise ValueError

        if "age" in arguments and arguments["age"] < 20:

            return {
                "error": "This calculator is for ages 20 or older."
            }

        # Prevent duplicate execution in the same conversation turn
        token = (
            function_name,
            json.dumps(arguments, sort_keys=True)
        )

        if token not in seen:

            result = function(**arguments)

            seen[token] = result

        return seen[token]

    except (
        ValueError,
        TypeError,
        ArithmeticError,
        KeyError,
        OSError,
        AttributeError
    ):

        return {
            "error": (
                "Check the input values and fitness data file. "
                "No save confirmed."
            )
        }


# ==========================================
# 18. LLM AND TOOL CALLING LOOP
# ==========================================

def ask(client, history, user_message):

    messages = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT
                + f"\nToday's date: {date.today()}."
            )
        },

        *history,

        user_message
    ]

    # Store completed tools for this user request
    seen = {}

    # Prevent infinite tool calling loops
    for _ in range(6):

        try:

            response = client.chat.completions.create(

                model=MODEL,

                messages=messages,

                tools=TOOLS,

                tool_choice="auto",

                temperature=0
            )

            assistant_message = response.choices[0].message

        except OpenAIError as error:

            print(
                "Groq request failed:",
                type(error).__name__
            )

            break

        # No tool requested
        if not assistant_message.tool_calls:

            return (
                assistant_message.content
                or "Could you rephrase your question?"
            )

        # Store assistant's tool call request
        messages.append({

            "role": "assistant",

            "content": assistant_message.content,

            "tool_calls": [

                call.model_dump(
                    include={
                        "id",
                        "type",
                        "function"
                    }
                )

                for call in assistant_message.tool_calls
            ]
        })

        # Execute all requested tools
        for tool_call in assistant_message.tool_calls:

            result = execute_tool(tool_call, seen)

            # Send Python tool results back to the LLM
            tool_message = {

                "role": "tool",

                "tool_call_id": tool_call.id,

                "content": json.dumps(result)
            }

            messages.append(tool_message)

        # The LLM will interpret the tool results
        # during the next iteration.

    # Fallback if the API fails after executing a tool
    if seen:

        return (
            "Completed results: "
            + json.dumps(list(seen.values()))
        )

    return (
        "I couldn't finish this request. "
        "Check the Groq connection and settings."
    )


# ==========================================
# 19. MAIN FITNESS COACH AGENT
# ==========================================

def fitness_agent():

    if (
        not os.getenv("GROQ_API_BASE_URL")
        or not os.getenv("GROQ_API_KEY")
    ):

        raise SystemExit(
            "Set GROQ_API_BASE_URL and GROQ_API_KEY in .env."
        )

    # Initialize Groq through OpenAI-compatible SDK
    client = OpenAI(

        base_url=os.getenv("GROQ_API_BASE_URL"),

        api_key=os.getenv("GROQ_API_KEY")
    )

    # Load previous conversations
    history = load_memory()

    # Initial greeting
    print(
        "\nFitness Coach: What fitness goal "
        "can I help you with today?\n"
    )

    while True:

        user_input = input("You: ").strip()

        # Exit condition
        if user_input.lower() in ("exit", "quit"):

            break

        # Ignore empty input
        if not user_input:

            continue

        # Create user message
        user_message = {

            "role": "user",

            "content": user_input
        }

        # Get AI response
        answer = ask(
            client,
            history,
            user_message
        )

        # Display response
        print(
            "\nFitness Coach:",
            answer,
            "\n"
        )

        # Create assistant message
        assistant_message = {

            "role": "assistant",

            "content": answer
        }

        # Update short-term memory
        history.extend([
            user_message,
            assistant_message
        ])

        # Keep latest 40 messages in active context
        history = history[-40:]

        # Save persistent memory
        try:

            save_memory(user_message)

            save_memory(assistant_message)

        except OSError:

            print("Could not save conversation history.")


# ==========================================
# 20. RUN THE FITNESS COACH AGENT
# ==========================================

if __name__ == "__main__":

    try:

        fitness_agent()

    except (KeyboardInterrupt, EOFError):

        print()