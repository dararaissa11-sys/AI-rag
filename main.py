from fastapi import FastAPI
from app.services.rag_service import RAGService
from pydantic import BaseModel
import uvicorn

app = FastAPI(title="AI RAG Pro", version="1.0.0")

rag = RAGService()

class QueryRequest(BaseModel):
    question: str

@app.get("/")
def root():
    return {"status": "AI RAG Pro running 🚀"}

@app.post("/ask")
def ask_question(request: QueryRequest):
    response = rag.ask(request.question)
    return {"answer": response}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
