# # Step 1: Define the real Python function
# def add(a, b):
#     return a + b

# # Step 2: Describe the function to the model
# tools = [
#     {
#         "type": "function",
#         "function": {
#             "name": "add",
#             "description": "Add two numbers together.",
#             "parameters": {
#                 "type": "object",
#                 "properties": {
#                     "a": {"type": "number", "description": "First number"},
#                     "b": {"type": "number", "description": "Second number"}
#                 },
#                 "required": ["a", "b"]
#             }
#         }
#     }
# ]

# # Step 3: Ask the model to make a tool call
# response = client.chat.completions.create(
#     model=MODEL,
#     messages=[
#         {"role": "user", "content": "Please add 10 and 20 using the add tool."}
#     ],
#     tools=tools,
#     tool_choice="required"
# )

# # Step 4: Read the requested tool and its arguments
# tool_call = response.choices[0].message.tool_calls[0]
# arguments = json.loads(tool_call.function.arguments)

# # Step 5: Python executes the function
# result = add(arguments["a"], arguments["b"])

# print("Tool name:", tool_call.function.name)
# print("Arguments:", arguments)
# print("Python result:", result)


################################################################################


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
# 3. DEFINE THE REAL PYTHON FUNCTION
# =====================================================
# *args allows the function to receive any number
# of positional arguments.

def add(*args):

    return sum(args)


# =====================================================
# 4. DESCRIBE THE FUNCTION TO GEMINI
# =====================================================
# numbers is an ARRAY.
# Gemini can provide multiple numbers inside it.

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


# =====================================================
# 5. CREATE TOOL
# =====================================================

tools = types.Tool(

    function_declarations=[add_declaration]

)


# =====================================================
# 6. ASK GEMINI TO MAKE A TOOL CALL
# =====================================================
# ANY forces Gemini to request a function call.

try:

    response = client.models.generate_content(

        model=MODEL,

        contents="Please add 10, 22, 12, 5 and 20 using the add tool.",

        config=types.GenerateContentConfig(

            tools=[tools],

            tool_config=types.ToolConfig(

                function_calling_config=types.FunctionCallingConfig(

                    mode="ANY"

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


# =====================================================
# 7. READ THE REQUESTED TOOL AND ITS ARGUMENTS
# =====================================================
# Gemini returns a function_call object.
# Its arguments contain the numbers selected by Gemini.

function_call = None

if response.candidates:

    for part in response.candidates[0].content.parts:

        if part.function_call:

            function_call = part.function_call

            break


# =====================================================
# 8. PYTHON EXECUTES THE FUNCTION
# =====================================================

if function_call:

    tool_name = function_call.name

    arguments = dict(function_call.args)

    print("\n========== TOOL CALL DETAILS ==========")

    print("Tool name:", tool_name)

    print("Arguments:", arguments)


    # ---------------------------------------------
    # EXECUTE ADD FUNCTION
    # ---------------------------------------------

    if tool_name == "add":

        numbers = arguments.get("numbers")

        # Validate received arguments
        if not isinstance(numbers, list) or not numbers:

            raise ValueError("Invalid or empty numbers list.")

        if not all(
            isinstance(n, (int, float)) and not isinstance(n, bool)
            for n in numbers
        ):

            raise ValueError("All values must be valid numbers.")

        # Execute Python function
        result = add(*numbers)

        print("\n========== PYTHON EXECUTION ==========")

        print("Numbers received:", numbers)

        print("Python result:", result)


    else:

        print("Unknown tool:", tool_name)


else:

    print("\nGemini did not request a tool call.")

    print("Model response:", response.text)
