"""Streamlit application entry point for the RAG Course Assistant."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.demo_embeddings import DemoEmbeddings
from rag.demo_qa import DemoQuestionAnsweringChain
from rag.loader import DocumentLoader, PDFReadError, save_uploaded_pdfs
from rag.qa import QuestionAnsweringChain
from rag.retriever import RetrievalResult, Retriever
from rag.splitter import DocumentSplitter
from rag.vectorstore import VectorStoreManager


load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "vectorstore"))
DEFAULT_CHAT_MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"
OPENAI_MODE = "openai"
DEMO_MODE = "demo"


def has_openai_api_key() -> bool:
    """Return whether the OpenAI API key is configured."""
    return bool(os.getenv("OPENAI_API_KEY"))


def get_app_mode() -> str:
    """Return the active application mode."""
    return OPENAI_MODE if has_openai_api_key() else DEMO_MODE


def get_vectorstore_dir(mode: str) -> Path:
    """Return the mode-specific vector store directory."""
    if mode == DEMO_MODE:
        return VECTORSTORE_DIR / DEMO_MODE
    return VECTORSTORE_DIR


def create_vector_store_manager(mode: str) -> VectorStoreManager:
    """Create a vector store manager for the active mode."""
    if mode == DEMO_MODE:
        return VectorStoreManager(
            persist_dir=get_vectorstore_dir(mode),
            embeddings=DemoEmbeddings(),
        )

    return VectorStoreManager(
        persist_dir=get_vectorstore_dir(mode),
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )


def generate_answer(mode: str, question: str, documents: list) -> str:
    """Generate an answer using the active mode."""
    if mode == DEMO_MODE:
        return DemoQuestionAnsweringChain().answer(question, documents)

    return QuestionAnsweringChain(model=DEFAULT_CHAT_MODEL).answer(question, documents)


def render_mode_banner(mode: str) -> None:
    """Render the active mode details."""
    if mode == OPENAI_MODE:
        st.success("OpenAI Mode: using external LLM API")
        return

    st.warning("Demo Mode: using retrieved chunks only")
    st.info(
        "This mode does not call an external LLM. "
        "It demonstrates the retrieval pipeline only."
    )


def render_sources(documents: list) -> None:
    """Render source metadata and chunk previews."""
    st.subheader("Sources")

    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page")
        page_label = page + 1 if isinstance(page, int) else "Unknown"
        preview = document.page_content.strip().replace("\n", " ")

        with st.expander(f"{index}. {source} - Page {page_label}"):
            st.caption("Source chunk preview")
            st.write(preview[:1200])


def render_retrieval_debug(results: list[RetrievalResult]) -> None:
    """Render retrieval scores and chunk metadata for debugging."""
    st.subheader("Retrieval Debug Info")

    for index, result in enumerate(results, start=1):
        document = result.document
        source = document.metadata.get("source", "Unknown source")
        page = document.metadata.get("page")
        page_label = page + 1 if isinstance(page, int) else "Unknown"
        preview = document.page_content.strip().replace("\n", " ")

        with st.expander(f"Chunk {index}", expanded=index == 1):
            st.write(f"Score: {result.score:.2f}")
            st.write(f"File: {source}")
            st.write(f"Page: {page_label}")
            st.write("Chunk preview:")
            st.write(preview[:1200])


def main() -> None:
    """Run the application."""
    st.set_page_config(page_title="RAG Course Assistant")
    st.title("RAG Course Assistant")

    mode = get_app_mode()
    render_mode_banner(mode)
    vector_store_manager = create_vector_store_manager(mode)

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=4)
        show_retrieval_debug = st.checkbox(
            "Show Retrieval Debug Info",
            value=True,
        )
        build_index = st.button("Build vector store", type="primary")

    if build_index:
        if not uploaded_files:
            st.warning("Upload at least one PDF before building the vector store.")
        else:
            try:
                with st.status("Building vector store...", expanded=True) as status:
                    saved_paths = save_uploaded_pdfs(uploaded_files, DATA_DIR)
                    if not saved_paths:
                        st.warning("No valid PDF files were uploaded.")
                        st.stop()

                    st.write("Reading PDF files...")
                    documents = DocumentLoader(saved_paths).load()
                    if not documents:
                        st.warning("No readable text was found in the uploaded PDFs.")
                        st.stop()

                    st.write("Splitting documents...")
                    chunks = DocumentSplitter().split(documents)

                    st.write("Creating embeddings and saving FAISS index...")
                    vector_store_manager.build(chunks)
                    status.update(label="Vector store ready.", state="complete")
            except PDFReadError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unable to build vector store: {exc}")

    st.header("Ask a question")
    question = st.text_input("Question")
    ask = st.button("Ask")

    if ask:
        if not question.strip():
            st.warning("Enter a question before asking.")
            st.stop()

        if not vector_store_manager.exists():
            st.error("Vector store does not exist. Upload PDFs and build it first.")
            st.stop()

        try:
            with st.spinner("Retrieving context and generating an answer..."):
                vector_store = vector_store_manager.load()
                retrieval_results = Retriever(
                    vector_store,
                    top_k=top_k,
                ).retrieve_with_scores(question)
                retrieved_documents = [
                    result.document for result in retrieval_results
                ]

                if not retrieved_documents:
                    answer = generate_answer(mode, question, retrieved_documents)
                else:
                    answer = generate_answer(mode, question, retrieved_documents)

            st.subheader("Answer")
            st.write(answer)
            if retrieved_documents:
                render_sources(retrieved_documents)
            if show_retrieval_debug and retrieval_results:
                render_retrieval_debug(retrieval_results)
        except FileNotFoundError:
            st.error("Vector store does not exist. Upload PDFs and build it first.")
        except Exception as exc:
            st.error(f"Unable to answer the question: {exc}")


if __name__ == "__main__":
    main()
