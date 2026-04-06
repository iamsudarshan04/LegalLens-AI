# Legal Document Review Assistant

An AI agent that reads contracts, extracts clauses, flags risky terms, and answers legal questions using RAG.

## Quick Start

### 1. Set up environment
```bash
cp .env.example .env
# Add your ANTHROPIC_API_KEY and OPENAI_API_KEY to .env
pip install -r requirements.txt
```

### 2. Run the backend
```bash
uvicorn backend.main:app --reload
# API available at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### 3. Run the frontend (new terminal)
```bash
streamlit run app.py
# Opens at http://localhost:8501
```

## Architecture

```
User → Streamlit UI → FastAPI → LangGraph Agent
                                     │
                     ┌───────────────┼───────────────┐
                     ▼               ▼               ▼
              Doc Processor    Vector Store     Risk Engine
              (PyMuPDF/OCR)   (Chroma RAG)   (JSON Rules)
                     └───────────────┼───────────────┘
                                     ▼
                               Report Generator
```

## Project Structure

```
legal-doc-reviewer/
├── app.py                        # Streamlit frontend
├── requirements.txt
├── .env.example
└── backend/
    ├── main.py                   # FastAPI entry point
    ├── agent/
    │   ├── graph.py              # LangGraph pipeline definition
    │   └── nodes.py              # ingest, extract, classify, report nodes
    ├── processors/
    │   └── document.py           # PDF/DOCX text extraction + OCR
    ├── vector/
    │   └── store.py              # Chroma vector store + RAG chain
    ├── risk/
    │   ├── engine.py             # LLM-as-judge risk evaluator
    │   └── rules.json            # Domain knowledge: acceptable vs risky clauses
    └── reports/
        └── (extend here for PDF report generation)
```

## What makes this stand out

The `backend/risk/rules.json` file is the domain knowledge layer.
It defines what "good" and "bad" looks like for each clause type.
The agent doesn't just summarise — it judges. That's the differentiator.

## Extending the project

- Add `reportlab` PDF report generation in `backend/reports/`
- Add Pinecone for multi-user vector isolation
- Add a clause comparison mode (compare two contracts)
- Add a "suggest rewrite" feature for RED clauses
