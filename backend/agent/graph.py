from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Optional, Any
from .nodes import ingest_node, extract_node, classify_node, report_node


class DocumentState(TypedDict):
    """
    The shared state object that flows through every node in the graph.
    Each node reads from it and returns a partial update.
    """
    file_bytes: bytes          # raw uploaded file
    filename: str              # original filename (used to detect PDF vs DOCX)
    raw_text: str              # extracted plaintext
    page_map: dict             # {page_num: (char_start, char_end)}
    clauses: List[dict]        # clauses extracted by the LLM
    risk_flags: List[dict]     # clauses enriched with RED/AMBER/GREEN
    report: Optional[dict]     # final structured output
    messages: List[Any]        # message history (for future conversational mode)


def build_graph():
    """
    Compile the LangGraph review pipeline.

    Flow:
        ingest → extract → classify → report → END

    Each node is a pure async function: (state) → partial state update.
    """
    graph = StateGraph(DocumentState)

    graph.add_node("ingest", ingest_node)
    graph.add_node("extract", extract_node)
    graph.add_node("classify", classify_node)
    graph.add_node("generate_report", report_node)

    graph.set_entry_point("ingest")
    graph.add_edge("ingest", "extract")
    graph.add_edge("extract", "classify")
    graph.add_edge("classify", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()
