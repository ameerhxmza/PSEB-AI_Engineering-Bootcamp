"""The real model for Part E. pip install langchain-google-genai and set GOOGLE_API_KEY."""
from langchain_google_genai import ChatGoogleGenerativeAI


def gemini(model="gemini-2.5-flash"):
    return ChatGoogleGenerativeAI(model=model, temperature=0)
