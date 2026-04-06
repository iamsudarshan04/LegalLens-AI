"""
Builds and manages a Chroma vector store for the uploaded document.
Exposes a retrieval chain for the /qa endpoint.

Design: module-level singleton so the same store is reused across requests
within a single server session. In production you'd scope this per user/session.
"""
import os
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

_vectorstore: Chroma | None = None

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=60,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def build_vectorstore(text: str) -> Chroma:
    """
    Chunk the document text, embed each chunk, and store in Chroma.
    Called once per document upload in the ingest node.
    """
    global _vectorstore

    chunks = _splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    _vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        collection_name="legal_doc",
    )
    return _vectorstore


def get_qa_chain():
    """
    Return a retrieval chain backed by the current vector store.
    Raises RuntimeError if no document has been uploaded yet.
    Uses LCEL (LangChain Expression Language) pattern.
    """
    if _vectorstore is None:
        raise RuntimeError("No document loaded. Please upload a contract first.")

    retriever = _vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    llm = ChatGroq(
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    system_prompt = (
        "You are an AI assistant for analyzing legal documents. "
        "Use the provided contract text to answer questions accurately.\n\n"
        "Context from contract:\n{context}"
    )

    prompt = ChatPromptTemplate.from_template(system_prompt + "\n\nUser question: {input}")

    # Create a chain using LCEL: retriever -> format docs -> prompt -> llm
    chain = (
        {"context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])), "input": RunnablePassthrough()}
        | prompt
        | llm
    )
    return chain
