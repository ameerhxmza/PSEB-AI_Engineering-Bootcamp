"""Live demo with a real LLM (Part D). Needs: pip install google-genai, and GEMINI_API_KEY set."""
from llm import gemini_llm
from rag_agent import Retriever, answer_question, build_chunks, load_documents, run_agent

retriever = Retriever(build_chunks(load_documents("docs")))

questions = [
    "When does online check-in open?",                                   # plain RAG is enough
    "My Economy bag weighs 28 kg. How much extra will I pay?",          # needs search + calculator
    "I am flying with my 9 kg dog and my 10 year old flies alone next week. Total fees?",
    "Does Ravi Skyways serve vegetarian meals?",                          # not in the documents
]

for q in questions:
    print("=" * 70, "\nQ:", q)
    print("Plain RAG:", answer_question(q, retriever, gemini_llm))
    result = run_agent(q, retriever, gemini_llm)
    for s in result["steps"]:
        print(f"  -> {s['tool']}({s['input']})")
    print("Agent:", result["answer"])
