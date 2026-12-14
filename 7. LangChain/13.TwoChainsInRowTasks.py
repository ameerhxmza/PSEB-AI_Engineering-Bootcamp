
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
# 3. STORY VARIABLE
# =====================================================

story = """
In a future where books had disappeared and everyone depended on artificial intelligence, a young boy named Adam discovered an old library hidden beneath his grandfather's house. Dust covered the shelves, and thousands of forgotten books filled the room. Curious, he opened a small leather-bound book titled The Last Wish. Its pages contained a strange message: "Knowledge is the only treasure that grows when shared."

Adam began reading every book and learning about history, science, art, and humanity. He realized that people had become so dependent on technology that they had forgotten how to think, imagine, and question. He decided to share the library's knowledge with the world. At first, nobody listened, but slowly, curious children gathered around him. Years later, those children became teachers, scientists, and writers. The forgotten library had started a new revolution—not through machines, but through the power of human curiosity.
"""


# =====================================================
# 4. CREATE FUNCTION TO CALL GEMINI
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
# 5. WRAP FUNCTION USING RUNNABLELAMBDA
# =====================================================

llm = RunnableLambda(call_geminiLLM)


# =====================================================
# 6. CREATE OUTPUT PARSER
# =====================================================

parser = StrOutputParser()


# =====================================================
# 7. CREATE SUMMARY PROMPT
# =====================================================
# Accepts the story through {story}.
# Generates exactly 50 words.

def summary_prompt():

    return ChatPromptTemplate.from_template(

        "Summarize the following story in exactly 50 words. "
        "Preserve its main idea and important events. "
        "Do not add a title or explanation.\n\n"
        "Story:\n{story}\n\n"
        "Return only the 50-word summary."

    )


# =====================================================
# 8. CREATE TITLE PROMPT
# =====================================================
# Accepts the story through {story}.
# Generates exactly 5 words.

def title_prompt():

    return ChatPromptTemplate.from_template(

        "Create a meaningful and creative title for the "
        "following story using exactly 5 words. "
        "Do not add quotation marks or explanations.\n\n"
        "Story:\n{story}\n\n"
        "Return only the 5-word title."

    )


# =====================================================
# 9. CREATE TITLE WORD COUNT PROMPT
# =====================================================
# Accepts the generated title through {title}.
# Counts its words.

def word_count_prompt():

    return ChatPromptTemplate.from_template(

        "Count the number of words in the following title. "
        "Words are separated by spaces. "
        "Do not count punctuation as a separate word.\n\n"
        "Title: {title}\n\n"
        "Return only the numeric word count."

    )


# =====================================================
# 10. CREATE SUMMARY CHAIN
# =====================================================

summary_chain = (

    summary_prompt()

    | llm

    | parser

)


# =====================================================
# 11. CREATE TITLE CHAIN
# =====================================================

title_chain = (

    title_prompt()

    | llm

    | parser

)


# =====================================================
# 12. CREATE TITLE WORD COUNT CHAIN
# =====================================================

word_count_chain = (

    word_count_prompt()

    | llm

    | parser

)


# =====================================================
# 13. RUN SUMMARY AND TITLE CHAINS IN PARALLEL
# =====================================================
# Both chains receive the same story.
# They execute independently.

parallel_chain = RunnableParallel({

    "summary": summary_chain,

    "title": title_chain

})


# =====================================================
# 14. CONNECT TITLE WITH WORD COUNT CHAIN
# =====================================================
# The generated title is passed to word_count_chain.
# The summary is preserved in the final result.

both = (

    parallel_chain

    | RunnableParallel({

        "summary": RunnableLambda(lambda x: x["summary"]),

        "title": RunnableLambda(lambda x: x["title"]),

        "title_word_count": (

            RunnableLambda(
                lambda x: {"title": x["title"]}
            )

            | word_count_chain

        )

    })

)


# =====================================================
# 15. INVOKE THE COMPLETE CHAIN
# =====================================================

response = both.invoke({

    "story": story

})


# =====================================================
# 16. PRINT FINAL OUTPUT
# =====================================================

print("\n========== 50 WORD SUMMARY ==========")

print(response["summary"])


print("\n========== 5 WORD TITLE ==========")

print(response["title"])


print("\n========== TITLE WORD COUNT ==========")

print(response["title_word_count"])
