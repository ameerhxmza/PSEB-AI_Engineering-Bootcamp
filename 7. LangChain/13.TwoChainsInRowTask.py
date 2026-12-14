
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_core.output_parsers import StrOutputParser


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

model = "gemini-3.5-flash-lite"


# =====================================================
# 3. CREATE FUNCTION TO CALL GEMINI
# =====================================================

def call_geminiLLM(prompt_value):

    messages = prompt_value.to_messages()

    system_instruction = ""

    conversation = []

    for msg in messages:

        if msg.type == "system":

            system_instruction = msg.content

        elif msg.type == "human":

            conversation.append({
                "role": "user",
                "parts": [{"text": msg.content}]
            })

        elif msg.type == "ai":

            conversation.append({
                "role": "model",
                "parts": [{"text": msg.content}]
            })

    response = client.models.generate_content(

        model=model,

        contents=conversation,

        config=types.GenerateContentConfig(

            system_instruction=system_instruction,

            temperature=0

        )

    )

    return response.text.strip()


# =====================================================
# 4. WRAP FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 5. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 6. CREATE STORY PROMPT FUNCTION
# =====================================================
# Accepts a topic and generates a story of exactly
# three lines.

def story_prompt():

    return ChatPromptTemplate.from_template(
        "Write a creative story about {topic}. "
        "The story must contain exactly three lines. "
        "Do not use numbering, bullets, or a title. "
        "Reply with the story only."
    )


# =====================================================
# 7. CREATE SUMMARY PROMPT FUNCTION
# =====================================================
# Accepts the generated story through {story}.

def summary_prompt():

    return ChatPromptTemplate.from_template(
        "Summarize the following story in one or two sentences. "
        "Keep the main idea and important details.\n\n"
        "Story:\n{story}\n\n"
        "Reply with the summary only."
    )


# =====================================================
# 8. CREATE TITLE PROMPT FUNCTION
# =====================================================
# Accepts the generated story through {story}.

def title_prompt():

    return ChatPromptTemplate.from_template(
        "Create a short, creative, and meaningful title "
        "for the following story.\n\n"
        "Story:\n{story}\n\n"
        "Reply with the title only. Do not add explanations "
        "or quotation marks."
    )


# =====================================================
# 9. CREATE TITLE WORD COUNT PROMPT FUNCTION
# =====================================================
# Accepts the generated title through {title}.

def word_count_prompt():

    return ChatPromptTemplate.from_template(
        "Count the number of words in the following title. "
        "Count words separated by spaces; punctuation does "
        "not count as a separate word.\n\n"
        "Title: {title}\n\n"
        "Reply with the number only."
    )


# =====================================================
# 10. CREATE STORY CHAIN
# =====================================================

story_chain = (
    story_prompt()
    | llm
    | parser
)


# =====================================================
# 11. CREATE SUMMARY CHAIN
# =====================================================

summary_chain = (
    summary_prompt()
    | llm
    | parser
)


# =====================================================
# 12. CREATE TITLE CHAIN
# =====================================================

title_chain = (
    title_prompt()
    | llm
    | parser
)


# =====================================================
# 13. CREATE TITLE WORD COUNT CHAIN
# =====================================================

word_count_chain = (
    word_count_prompt()
    | llm
    | parser
)


# =====================================================
# 14. CONNECT ALL CHAINS INTO ONE WORKFLOW
# =====================================================
# Step 1: Generate the story.
# Step 2: Convert the story into a dictionary.
# Step 3: Run summary and title chains in parallel.
# Step 4: Pass the generated title to the word count chain.
# Step 5: Return all results together.

both = (

    story_chain

    | (lambda story: {"story": story})

    | RunnableParallel({

        "story": RunnableLambda(lambda x: x["story"]),

        "summary": summary_chain,

        "title": title_chain

    })

    | RunnableParallel({

        "story": RunnableLambda(lambda x: x["story"]),

        "summary": RunnableLambda(lambda x: x["summary"]),

        "title": RunnableLambda(lambda x: x["title"]),

        "title_word_count": (
            RunnableLambda(lambda x: {"title": x["title"]})
            | word_count_chain
        )

    })

)


# =====================================================
# 15. INVOKE THE COMPLETE WORKFLOW
# =====================================================

response = both.invoke({

    "topic": "A young boy who discovers a magical book"

})


# =====================================================
# 16. PRINT FINAL OUTPUT
# =====================================================

print("\n========== GENERATED STORY ==========")
print(response["story"])

print("\n========== STORY SUMMARY ==========")
print(response["summary"])

print("\n========== STORY TITLE ==========")
print(response["title"])

print("\n========== TITLE WORD COUNT ==========")
print(response["title_word_count"])
