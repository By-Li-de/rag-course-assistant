# RAG Course Assistant

A Retrieval-Augmented Generation application for technical course documents.

## Project Overview

RAG Course Assistant is a Streamlit application for asking questions about uploaded course PDFs. It loads PDF content, splits text into chunks, stores those chunks in a FAISS vector index, retrieves relevant context for a question, and displays both the answer and the supporting source chunks.

## Features

- Upload one or more PDF files.
- Save uploaded PDFs to the `data/` directory.
- Load PDF text with LangChain and PyPDF.
- Split documents with `RecursiveCharacterTextSplitter`.
- Build and persist a FAISS vector store.
- Retrieve top-k relevant chunks for user questions.
- Display answers with source file names, page numbers, and chunk previews.
- Run with OpenAI API models or local Demo Mode.

## System Architecture

The app is organized into small modules:

- `app.py`: Streamlit UI and workflow orchestration.
- `rag/loader.py`: PDF saving and loading.
- `rag/splitter.py`: Document chunking.
- `rag/vectorstore.py`: FAISS index creation and loading.
- `rag/retriever.py`: Similarity search.
- `rag/qa.py`: OpenAI-backed answer generation.
- `rag/demo_embeddings.py`: Local deterministic embeddings for Demo Mode.
- `rag/demo_qa.py`: Extractive demo answers from retrieved chunks.

## OpenAI Mode

OpenAI Mode is enabled automatically when `OPENAI_API_KEY` is available. It uses `OpenAIEmbeddings` for vector embeddings and `ChatOpenAI` for answer generation. Answers are instructed to use only the retrieved document context.

## Demo Mode

Demo Mode is enabled automatically when `OPENAI_API_KEY` is not available. It does not call any external LLM API. It still demonstrates the full retrieval pipeline by using local deterministic embeddings, FAISS retrieval, and generic extractive QA over retrieved chunks.

Demo Mode is an extractive retrieval demo, not true LLM generation. It splits retrieved chunks into sentences, scores sentence relevance against query keywords with basic typo tolerance, and returns the most relevant source sentences with citations. It does not synthesize new facts beyond the uploaded documents.

## Installation

```bash
python3 -m pip install -r requirements.txt
```

## Usage

```bash
python3 -m streamlit run app.py
```

Then upload PDFs, build the vector store, and ask questions about the uploaded documents.

## Environment Variables

Create a `.env` file from `.env.example` when using OpenAI Mode.

```bash
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
DATA_DIR=data
VECTORSTORE_DIR=vectorstore
```

Do not commit `.env`.

## Technology Stack

- Python
- Streamlit
- LangChain
- OpenAI API
- FAISS
- PyPDF
- python-dotenv

## Future Improvements

- Add persistent document metadata management.
- Support deleting or rebuilding indexes per document set.
- Add richer citation formatting.
- Add automated tests with sample PDFs.
- Support additional document formats.
