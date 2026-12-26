from fastapi import FastAPI
from routes.ask import router as ask_router




app = FastAPI(
    title="FastAPI LLM API",
    description="A FastAPI application that interacts with a large language model (LLM) to answer questions.",
    version="1.0.0",
)


@app.get("/")
async def root():
    return {"message": "Welcome to the FastAPI LLM API. Use the /api/ask endpoint to ask questions."}

app.include_router(ask_router, prefix="/api", tags=["Ask"])