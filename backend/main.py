from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn

load_dotenv()

from .agent.graph import build_graph
from .vector.store import get_qa_chain

app = FastAPI(title="Legal Document Review API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Build the LangGraph agent once at startup
agent_graph = build_graph()


class QARequest(BaseModel):
    question: str


@app.get("/")
async def root():
    return {
        "name": "Legal Document Review API",
        "version": "1.0.0",
        "docs": "http://localhost:8000/docs",
        "endpoints": {
            "GET /health": "Health check",
            "POST /review": "Upload and review a legal document",
            "POST /qa": "Ask a question about the uploaded document"
        }
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/review")
async def review_document(file: UploadFile = File(...)):
    """
    Accept a PDF or DOCX contract, run the full review pipeline,
    and return structured clause analysis with risk flags.
    """
    if not file.filename.endswith((".pdf", ".docx")):
        raise HTTPException(status_code=400, detail="Only PDF and DOCX files are supported.")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        result = await agent_graph.ainvoke({
            "file_bytes": content,
            "filename": file.filename,
            "raw_text": "",
            "page_map": {},
            "clauses": [],
            "risk_flags": [],
            "report": None,
            "messages": [],
        })
        return result.get("report", {})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/qa")
async def question_answer(req: QARequest):
    """
    Answer a natural-language question about the most recently uploaded document.
    Requires /review to have been called first.
    """
    try:
        chain = get_qa_chain()
        result = chain.invoke({"query": req.question})
        return {
            "answer": result["result"],
            "sources": [
                doc.page_content[:200] for doc in result.get("source_documents", [])
            ],
        }
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
