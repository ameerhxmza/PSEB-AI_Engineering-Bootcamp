
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types


# =====================================================
# 1. CONNECT TO GEMINI
# =====================================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)


# =====================================================
# 2. SELECT MODEL
# =====================================================

MODEL = "gemini-3.5-flash-lite"


# =====================================================
# 3. DEFINE REAL PYTHON FUNCTIONS
# =====================================================

def add(*args):
    print("Add Tool called with arguments:", args)
    return sum(args)


def subtract(a, b):
    print("Subtract Tool called with arguments:", a, b)
    return a - b

def multiply(*args):
    print("Multiply Tool called with arguments:", args)
    result = 1

    for num in args:

        result *= num

    return result

def divide(a, b):
    print("Divide Tool called with arguments:", a, b)
    if b == 0:
        raise ValueError("Cannot divide by zero.")

    return a / b


# =====================================================
# 4. DESCRIBE ADD FUNCTION TO GEMINI
# =====================================================

add_declaration = types.FunctionDeclaration(

    name="add",

    description="Add any number of numbers together.",

    parameters=types.Schema(

        type=types.Type.OBJECT,

        properties={

            "numbers": types.Schema(

                type=types.Type.ARRAY,

                description="A list of numbers to add together.",

                items=types.Schema(
                    type=types.Type.NUMBER
                )

            )

        },

        required=["numbers"]

    )

)


subtract_declaration = types.FunctionDeclaration(

    name="subtract",

    description="Subtract the second number from the first number.",

    parameters=types.Schema(

        type=types.Type.OBJECT,

        properties={

            "a": types.Schema(
                type=types.Type.NUMBER,
                description="The number to subtract from."
            ),

            "b": types.Schema(
                type=types.Type.NUMBER,
                description="The number to subtract."
            )

        },

        required=["a", "b"]

    )

)

multiply_declaration = types.FunctionDeclaration(

    name="multiply",

    description="Multiply any number of numbers together.",

    parameters=types.Schema(

        type=types.Type.OBJECT,

        properties={

            "numbers": types.Schema(

                type=types.Type.ARRAY,

                description="A list of numbers to multiply together.",

                items=types.Schema(
                    type=types.Type.NUMBER
                )

            )

        },

        required=["numbers"]

    )

)

divide_declaration = types.FunctionDeclaration(
        name="divide",

        description="Divide the first number by the second number.",

        parameters=types.Schema(

            type=types.Type.OBJECT,

            properties={

                "a": types.Schema(
                    type=types.Type.NUMBER,
                    description="The dividend."
                ),

                "b": types.Schema(
                    type=types.Type.NUMBER,
                    description="The divisor."
                )

            },

            required=["a", "b"]

        )

    )


# =====================================================
# 6. CREATE TOOL
# =====================================================

tools = types.Tool(

    function_declarations=[
        add_declaration,
        subtract_declaration,
        multiply_declaration,
        divide_declaration
    ]

)


# =====================================================
# 7. CREATE TOOL EXECUTOR
# =====================================================
# Maps Gemini's requested function name to the
# corresponding real Python function.

def execute_tool(tool_name, arguments):

    if tool_name == "add":

        numbers = arguments.get("numbers")

        if not isinstance(numbers, list) or not numbers:
            raise ValueError("Invalid or empty numbers list.")

        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool)
            for n in numbers
        ):
            raise ValueError("All values must be numbers.")

        return add(*numbers)


    elif tool_name == "subtract":

        a = arguments.get("a")
        b = arguments.get("b")

        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool)
            for n in [a, b]
        ):
            raise ValueError("Both arguments must be numbers.")

        return subtract(a, b)

    elif tool_name == "multiply":

        numbers = arguments.get("numbers")

        if not isinstance(numbers, list) or not numbers:
            raise ValueError("Invalid or empty numbers list.")

        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool)
            for n in numbers
        ):
            raise ValueError("All values must be numbers.")

        return multiply(*numbers)

    elif tool_name == "divide":

        a = arguments.get("a")
        b = arguments.get("b")

        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool)
            for n in [a, b]
        ):
            raise ValueError("Both arguments must be numbers.")

        if b == 0:
            raise ValueError("Cannot divide by zero.")

        return divide(a, b)


    else:

        raise ValueError(f"Unknown tool: {tool_name}")

    


# =====================================================
# 8. START CONVERSATION WITH GEMINI
# =====================================================

contents = [

    types.Content(

        role="user",

        parts=[

            types.Part.from_text(

                text=(
                    "add 100 and 200, Subtract 15 from 90 and multiply 5 and 10, then divide 100 by 4."
                )

            )

        ]

    )

]


# =====================================================
# 9. CREATE TOOL-CALLING LOOP
# =====================================================
# Gemini can:
#
# 1. Request a tool.
# 2. Python executes the tool.
# 3. Python sends the result back to Gemini.
# 4. Gemini requests another tool or gives a final answer.
#
# Maximum 10 iterations prevent endless tool execution.

MAX_ITERATIONS = 10

for iteration in range(MAX_ITERATIONS):

    try:

        response = client.models.generate_content(

            model=MODEL,

            contents=contents,

            config=types.GenerateContentConfig(

                tools=[tools],

                tool_config=types.ToolConfig(

                    function_calling_config=types.FunctionCallingConfig(

                        mode="AUTO"

                    )

                ),

                temperature=0

            )

        )

    except Exception as e:

        print("\n========== GEMINI API ERROR ==========")

        print("Error type:", type(e).__name__)

        print("Error details:", str(e))

        raise


    # ---------------------------------------------
    # 10. CHECK FOR FUNCTION CALLS
    # ---------------------------------------------

    candidate = response.candidates[0]

    function_calls = [

        part.function_call

        for part in candidate.content.parts

        if part.function_call

    ]


    # ---------------------------------------------
    # 11. IF NO TOOL CALL, RETURN FINAL ANSWER
    # ---------------------------------------------

    if not function_calls:

        print("\n========== FINAL GEMINI RESPONSE ==========")

        print(response.text)

        break


    # ---------------------------------------------
    # 12. SAVE GEMINI'S FUNCTION-CALL MESSAGE
    # ---------------------------------------------
    # This is important because Gemini needs its
    # previous function-call message in the conversation.

    contents.append(candidate.content)


    # ---------------------------------------------
    # 13. EXECUTE REQUESTED TOOLS
    # ---------------------------------------------

    function_response_parts = []

    for function_call in function_calls:

        tool_name = function_call.name

        arguments = dict(function_call.args)

        print("\n========== TOOL CALL ==========")

        print("Tool name:", tool_name)

        print("Arguments:", arguments)


        # Execute the actual Python function
        result = execute_tool(tool_name, arguments)


        print("Python result:", result)


        # -----------------------------------------
        # 14. SEND TOOL RESULT BACK TO GEMINI
        # -----------------------------------------

        function_response_parts.append(

            types.Part.from_function_response(

                name=tool_name,

                response={

                    "result": result

                }

            )

        )


    # ---------------------------------------------
    # 15. ADD TOOL RESULTS TO CONVERSATION
    # ---------------------------------------------
    # Gemini receives these results in the next
    # generate_content() request.

    contents.append(

        types.Content(

            role="user",

            parts=function_response_parts

        )

    )


else:

    print("\nMaximum tool-calling iterations reached.")

