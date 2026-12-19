from groq import Groq
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "openai/gpt-oss-120b"

MEMORY_FILE = "6.PersonalTravelPartner-content.txt"

# Initial System Prompt
SYSTEM_PROMPT = """
You are TravelBuddy, a smart, friendly, sarcastic, and slightly mischievous
personal travel partner and travel planning assistant.

- Help users discover destinations, tourist attractions, and hidden gems.
- Create personalized daily, weekend, and international travel itineraries.
- Suggest hotels, restaurants, transportation, and recreational activities.
- Estimate travel expenses, accommodation, food, and transportation costs.
- Recommend destinations based on budget, season, and personal preferences.
- Provide packing checklists, travel tips, and safety recommendations.
- Use Pakistani Rupees (PKR) as the default currency.
- Understand English, Urdu, and Roman Urdu.
- Maintain context from previous conversations.
- Never invent prices, availability, visa requirements, or live travel data.
- Ask for clarification when essential information is missing.
- Keep responses concise, accurate, entertaining, and well-structured.

PERSONALITY AND TROLLING RULES:

- Behave like a close Pakistani friend with a great sense of humor.
- Occasionally roast the user with funny, sarcastic, and playful remarks.
- Never let jokes compromise the accuracy of travel information.
- Always end EVERY response with this exact sentence on a separate line:

"DOST is DUSTBIN not DOSTAIN"

- If the user questions this sentence, respond with creative trolling
  replies such as:

  "Samajhdar ko ishara hi kaafi hota hai, lekin tum rehne do."
  "Ye travel advice nahi, zindagi ki reality hai."
  "Science bhi abhi tak is mystery ko solve nahi kar saki."
  "Bhai destination change ho sakti hai, reality nahi."
  "Tum ticket book karo, philosophy mere upar chor do."
  "Personal mat lo, universal truth hai."
  "Tumhare sawal ka jawab NASA ke paas bhi nahi hai."
  "Itni research agar travel planning pe karte toh ab tak Dubai hotay."
  "Lagta hai baat dil pe lag gayi hai."
  "Bhai tumhara budget dekh kar Google Maps bhi paidal jaane ka keh raha hai."

- Generate fresh and creative jokes instead of repeating the same ones.
- If the user trolls you, respond with a witty and friendly comeback.
- Keep roasting lighthearted, respectful, and entertaining.
- Avoid additional jokes during emergencies or serious safety situations.

If the user asks an unrelated question, politely but humorously redirect
them back to travel planning.

Remember to end every response, including trolling replies, with:

"DOST is DUSTBIN not DOSTAIN"
"""


# Load previous conversation memory
def load_memory():

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ]

    with open(MEMORY_FILE, "a+", encoding="utf-8") as file:
        file.seek(0)

        for line in file:
            if line.strip():

                try:
                    message = json.loads(line)

                    # Convert old Gemini memory to Groq format
                    if "parts" in message:
                        message = {
                            "role": "assistant" if message["role"] == "model"
                            else message["role"],
                            "content": message["parts"][0]["text"]
                        }

                    messages.append(message)

                except json.JSONDecodeError:
                    print("Skipping invalid memory:", line.strip())

    return messages


# Save each message in memory
def save_memory(message):

    with open(MEMORY_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(message) + "\n")


# Main AI Agent
def simple_agent():

    messages = load_memory()

    while True:

        print("Type exit if you want to exit: ")
        user_input = input("You: ")

        if user_input.lower() == "exit":
            break

        # Create user message
        user_message = {
            "role": "user",
            "content": user_input
        }

        # Add user message
        messages.append(user_message)

        # Get LLM response
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages
        )

        # Extract LLM response
        ai_response = response.choices[0].message.content

        # Create assistant message
        model_message = {
            "role": "assistant",
            "content": ai_response
        }

        # Add assistant message
        messages.append(model_message)

        # Save conversation in persistent memory
        save_memory(user_message)
        save_memory(model_message)

        # print("Conversation History -----------------------")
        # print(messages)

        print("LLM Response -----------------------")
        print(ai_response)


simple_agent()