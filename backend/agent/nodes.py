"""
Each function here is a LangGraph node.
A node receives the full DocumentState dict and returns a PARTIAL update —
only the keys it changes. LangGraph merges the update back into the state.
"""
import json
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

from ..processors.document import extract_text
from ..vector.store import build_vectorstore
from ..risk.engine import evaluate_clauses

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant",
    temperature=0
)

# ── Prompt: clause extraction ──────────────────────────────────────────────
EXTRACT_PROMPT = ChatPromptTemplate.from_template("""
You are a senior legal analyst. Extract all significant clauses from the contract below.

For each clause return a JSON object with these fields:
  - type: one of (indemnity | liability | termination | governing_law | ip_ownership | data_protection | payment | warranty | confidentiality | other)
  - text: the verbatim clause text (truncate at 400 chars if very long)
  - page: integer page number if determinable, else null

Return ONLY a valid JSON array. No markdown fences, no explanation.

CONTRACT TEXT (first 12000 chars):
{text}
""")


# ── Node 1: Ingest ─────────────────────────────────────────────────────────
async def ingest_node(state: dict) -> dict:
    """
    Extract raw text from the uploaded file and build the vector store.
    """
    raw_text, page_map = extract_text(state["file_bytes"], state["filename"])
    build_vectorstore(raw_text)   # populates the module-level singleton
    return {**state, "raw_text": raw_text, "page_map": page_map}


# ── Node 2: Extract ────────────────────────────────────────────────────────
async def extract_node(state: dict) -> dict:
    """
    Send the document text to the LLM and receive a structured list of clauses.
    """
    text_slice = state["raw_text"][:12000]  # keep within context window safely
    response = await llm.ainvoke(
        EXTRACT_PROMPT.format_messages(text=text_slice)
    )
    raw = response.content.strip()

    # Strip accidental markdown fences if the model added them
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    try:
        clauses = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: return a single unparsed clause so the pipeline doesn't crash
        clauses = [{"type": "other", "text": raw[:500], "page": None}]

    return {**state, "clauses": clauses}


# ── Node 3: Classify ───────────────────────────────────────────────────────
async def classify_node(state: dict) -> dict:
    """
    Run each extracted clause through the risk engine.
    Returns clauses enriched with risk, reasoning, and recommendation fields.
    """
    import asyncio
    # Run synchronous evaluate_clauses in a thread pool to avoid blocking
    risk_flags = await asyncio.to_thread(evaluate_clauses, state["clauses"], llm)
    return {**state, "risk_flags": risk_flags}


# ── Node 4: Report ─────────────────────────────────────────────────────────
async def report_node(state: dict) -> dict:
    """
    Aggregate the flagged clauses into a final report structure.
    """
    flags = state["risk_flags"]
    report = {
        "filename": state["filename"],
        "clauses": flags,
        "summary": {
            "total": len(flags),
            "red":   sum(1 for c in flags if c.get("risk") == "RED"),
            "amber": sum(1 for c in flags if c.get("risk") == "AMBER"),
            "green": sum(1 for c in flags if c.get("risk") == "GREEN"),
        },
    }
    return {**state, "report": report}
