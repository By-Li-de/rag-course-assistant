"""Streamlit application entry point for the RAG Course Assistant."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.loader import DocumentLoader, PDFReadError, save_uploaded_pdfs
from rag.qa import QuestionAnsweringChain
from rag.retriever import Retriever
from rag.splitter import DocumentSplitter
from rag.vectorstore import VectorStoreManager


load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
VECTORSTORE_DIR = Path(os.getenv("VECTORSTORE_DIR", "vectorstore"))
DEFAULT_CHAT_MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
DEFAULT_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small"


def has_openai_api_key() -> bool:
    """Return whether the OpenAI API key is configured."""
    return bool(os.getenv("OPENAI_API_KEY"))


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


def main() -> None:
    """Run the application."""
    st.set_page_config(page_title="RAG Course Assistant")
    st.title("RAG Course Assistant")

    if not has_openai_api_key():
        st.error("OPENAI_API_KEY is not set. Add it to your environment or .env file.")
        st.stop()

    vector_store_manager = VectorStoreManager(
        persist_dir=VECTORSTORE_DIR,
        embedding_model=DEFAULT_EMBEDDING_MODEL,
    )

    with st.sidebar:
        st.header("Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=4)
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
                retrieved_documents = Retriever(vector_store, top_k=top_k).retrieve(question)

                if not retrieved_documents:
                    st.warning("No relevant context was found.")
                    st.stop()

                answer = QuestionAnsweringChain(model=DEFAULT_CHAT_MODEL).answer(
                    question,
                    retrieved_documents,
                )

            st.subheader("Answer")
            st.write(answer)
            render_sources(retrieved_documents)
        except FileNotFoundError:
            st.error("Vector store does not exist. Upload PDFs and build it first.")
        except Exception as exc:
            st.error(f"Unable to answer the question: {exc}")


if __name__ == "__main__":
    main()
