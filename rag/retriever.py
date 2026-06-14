"""Retriever setup utilities."""

from langchain_core.documents import Document


class Retriever:
    """Retrieve relevant chunks for a user query."""

    def __init__(self, vector_store, top_k: int = 4) -> None:
        """Initialize the retriever with a vector store and result count."""
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[Document]:
        """Retrieve candidate chunks for the given query."""
        return self.vector_store.similarity_search(query, k=self.top_k)
