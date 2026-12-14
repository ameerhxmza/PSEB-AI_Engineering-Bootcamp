
import os
import requests

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==================================================
# 1. LOAD API KEYS
# ==================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

if not OPENWEATHER_API_KEY:
    raise ValueError("OPENWEATHER_API_KEY not found in .env")


# ==================================================
# 2. INITIALIZE GEMINI
# ==================================================

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL = "gemini-3.5-flash-lite"


# ==================================================
# 3. DEFINE WEATHER FUNCTION
# ==================================================

def get_current_weather(location):

    """
    Get current weather information for a city.

    Args:
        location: City name, optionally with country.
                  Example: London, UK
    """

    try:

        # ------------------------------------------
        # STEP 1: CONVERT CITY NAME INTO COORDINATES
        # ------------------------------------------

        geocoding_url = (
            "https://api.openweathermap.org/geo/1.0/direct"
        )

        geocoding_params = {
            "q": location,
            "limit": 1,
            "appid": OPENWEATHER_API_KEY
        }

        geo_response = requests.get(
            geocoding_url,
            params=geocoding_params,
            timeout=15
        )

        geo_response.raise_for_status()

        locations = geo_response.json()

        if not locations:
            return {
                "error": f"Location '{location}' was not found."
            }

        latitude = locations[0]["lat"]
        longitude = locations[0]["lon"]

        city = locations[0]["name"]
        country = locations[0].get("country", "")

        state = locations[0].get("state", "")


        # ------------------------------------------
        # STEP 2: GET CURRENT WEATHER
        # ------------------------------------------

        weather_url = (
            "https://api.openweathermap.org/data/2.5/weather"
        )

        weather_params = {
            "lat": latitude,
            "lon": longitude,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric"
        }

        weather_response = requests.get(
            weather_url,
            params=weather_params,
            timeout=15
        )

        weather_response.raise_for_status()

        data = weather_response.json()


        # ------------------------------------------
        # STEP 3: EXTRACT USEFUL WEATHER INFORMATION
        # ------------------------------------------

        weather_info = {
            "location": city,
            "state": state,
            "country": country,

            "temperature_celsius": data["main"]["temp"],
            "feels_like_celsius": data["main"]["feels_like"],

            "minimum_temperature": data["main"]["temp_min"],
            "maximum_temperature": data["main"]["temp_max"],

            "weather": data["weather"][0]["main"],
            "description": data["weather"][0]["description"],

            "humidity_percent": data["main"]["humidity"],
            "pressure_hpa": data["main"]["pressure"],

            "wind_speed_meters_per_second": data["wind"]["speed"],
            "cloudiness_percent": data["clouds"]["all"],

            "visibility_meters": data.get("visibility"),

        }

        return weather_info


    except requests.exceptions.HTTPError as e:

        return {
            "error": f"OpenWeather API HTTP error: {str(e)}"
        }

    except requests.exceptions.RequestException as e:

        return {
            "error": f"Weather API connection error: {str(e)}"
        }

    except (KeyError, IndexError, TypeError) as e:

        return {
            "error": f"Unexpected weather API response: {str(e)}"
        }


# ==================================================
# 4. DEFINE GEMINI FUNCTION DECLARATION
# ==================================================

weather_declaration = types.FunctionDeclaration(

    name="get_current_weather",

    description=(
        "Get real-time current weather information "
        "for a specific city or location."
    ),

    parameters=types.Schema(

        type=types.Type.OBJECT,

        properties={

            "location": types.Schema(
                type=types.Type.STRING,
                description=(
                    "City name, optionally with country. "
                    "Example: London, UK or Lahore, Pakistan."
                )
            )

        },

        required=["location"]
    )
)


# ==================================================
# 5. REGISTER TOOL WITH GEMINI
# ==================================================

weather_tool = types.Tool(
    function_declarations=[weather_declaration]
)


# ==================================================
# 6. SYSTEM INSTRUCTION
# ==================================================

SYSTEM_INSTRUCTION = """
You are a helpful weather assistant.

Rules:

1. Use the get_current_weather tool whenever the user
   asks about current weather conditions.

2. Never invent weather information.

3. Only provide weather details returned by the tool.

4. If the user does not specify a location, ask for one.

5. If the tool returns an error, explain it clearly.

6. Present weather information in a clear and readable way.

7. Mention temperatures in Celsius.

8. Explain that this tool provides current weather,
   not future forecasts.

9. You can answer normal conversational questions
   without calling the weather tool.
"""


# ==================================================
# 7. CHAT HISTORY
# ==================================================

contents = []


# ==================================================
# 8. CHATBOT LOOP
# ==================================================

MAX_TOOL_ROUNDS = 5

print("\n========================================")
print("       GEMINI WEATHER CHATBOT")
print("========================================")
print("Ask about the current weather of any city.")
print("Type 'exit' to stop.\n")


while True:

    user_query = input("You: ").strip()

    if user_query.lower() in ["exit", "quit", "bye"]:
        print("\nAssistant: Goodbye!")
        break

    if not user_query:
        continue


    # Add user message to conversation history

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=user_query)
            ]
        )
    )


    # ----------------------------------------------
    # GEMINI TOOL-CALLING LOOP
    # ----------------------------------------------

    for iteration in range(MAX_TOOL_ROUNDS):

        try:

            response = client.models.generate_content(

                model=MODEL,

                contents=contents,

                config=types.GenerateContentConfig(

                    system_instruction=SYSTEM_INSTRUCTION,

                    tools=[weather_tool],

                    tool_config=types.ToolConfig(

                        function_calling_config=(
                            types.FunctionCallingConfig(
                                mode="AUTO"
                            )
                        )
                    ),

                    temperature=0
                )
            )

        except Exception as e:

            print("\nGemini API Error:")
            print(type(e).__name__, str(e))

            break


        if not response.candidates:
            print("\nAssistant: Gemini returned no response.")
            break

        candidate = response.candidates[0]

        function_calls = [

            part.function_call

            for part in candidate.content.parts

            if part.function_call

        ]


        # ------------------------------------------
        # CASE 1: GEMINI RETURNS NORMAL TEXT
        # ------------------------------------------

        if not function_calls:

            print("\nAssistant:")

            print(response.text or "I couldn't generate a response.")

            break


        # ------------------------------------------
        # CASE 2: GEMINI REQUESTS A TOOL
        # ------------------------------------------

        # Save Gemini's function-call message
        contents.append(candidate.content)

        function_response_parts = []


        for function_call in function_calls:

            tool_name = function_call.name

            arguments = dict(function_call.args)


            print("\n========== TOOL CALL ==========")

            print("Tool:", tool_name)

            print("Arguments:", arguments)


            # --------------------------------------
            # EXECUTE PYTHON FUNCTION
            # --------------------------------------

            if tool_name == "get_current_weather":

                result = get_current_weather(
                    location=arguments["location"]
                )

            else:

                result = {
                    "error": f"Unknown tool: {tool_name}"
                }


            print("\nTool Result:", result)


            # --------------------------------------
            # SEND TOOL RESULT BACK TO GEMINI
            # --------------------------------------

            function_response_parts.append(

                types.Part.from_function_response(

                    name=tool_name,

                    response={
                        "result": result
                    }

                )

            )


        # Add tool results to conversation history

        contents.append(

            types.Content(

                role="user",

                parts=function_response_parts

            )

        )


    else:

        print("\nAssistant: Maximum tool-calling rounds reached.")
