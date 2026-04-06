import streamlit as st
import requests
import json

st.set_page_config(page_title="Legal Doc Reviewer", layout="wide", page_icon="⚖️")

st.title("⚖️ Legal Document Review Assistant")
st.caption("Upload a contract to identify risky clauses, flag deviations, and ask questions.")

# ── Session state ──────────────────────────────────────────────────────────
if "review_result" not in st.session_state:
    st.session_state.review_result = None

API_BASE = "http://localhost:8000"

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")
    st.info("Make sure the FastAPI backend is running:\n```\nuvicorn backend.main:app --reload\n```")
    if st.button("Clear session"):
        st.session_state.review_result = None
        st.rerun()

# ── Upload ─────────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload contract (PDF or DOCX)",
    type=["pdf", "docx"],
    help="Scanned PDFs are supported via OCR"
)

if uploaded_file and st.button("🔍 Analyse document", type="primary"):
    with st.spinner("Extracting text, classifying clauses, and evaluating risk..."):
        try:
            resp = requests.post(
                f"{API_BASE}/review",
                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                timeout=120
            )
            resp.raise_for_status()
            st.session_state.review_result = resp.json()
        except Exception as e:
            st.error(f"Error calling backend: {e}")

# ── Results ────────────────────────────────────────────────────────────────
result = st.session_state.review_result
if result:
    summary = result.get("summary", {})
    col1, col2, col3 = st.columns(3)
    col1.metric("🔴 High risk", summary.get("red", 0))
    col2.metric("🟡 Medium risk", summary.get("amber", 0))
    col3.metric("🟢 Low risk", summary.get("green", 0))

    st.divider()

    risk_filter = st.selectbox("Filter by risk level", ["All", "RED", "AMBER", "GREEN"])

    clauses = result.get("clauses", [])
    if risk_filter != "All":
        clauses = [c for c in clauses if c.get("risk") == risk_filter]

    ICONS = {"RED": "🔴", "AMBER": "🟡", "GREEN": "🟢"}
    for clause in clauses:
        icon = ICONS.get(clause.get("risk"), "⚪")
        label = f"{icon} {clause.get('type', 'Unknown').replace('_', ' ').title()}"
        if clause.get("page"):
            label += f"  —  Page {clause['page']}"
        with st.expander(label):
            st.markdown(f"**Clause text:**\n> {clause.get('text', 'N/A')}")
            st.markdown(f"**Risk assessment:** {clause.get('reasoning', '')}")
            if clause.get("recommendation"):
                st.warning(f"💡 {clause['recommendation']}")

    # ── Q&A ──────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Ask a question about this document")
    question = st.text_input(
        "e.g. What happens if we breach section 7? What is the liability cap?",
        placeholder="Type your question here..."
    )
    if question and st.button("Ask"):
        with st.spinner("Searching document..."):
            try:
                qa_resp = requests.post(
                    f"{API_BASE}/qa",
                    json={"question": question},
                    timeout=60
                )
                qa_resp.raise_for_status()
                st.markdown(qa_resp.json().get("answer", "No answer returned."))
            except Exception as e:
                st.error(f"QA error: {e}")
