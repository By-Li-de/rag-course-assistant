"""Retriever setup utilities."""

from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved document and its similarity score."""

    document: Document
    score: float


class Retriever:
    """Retrieve relevant chunks for a user query."""

    def __init__(self, vector_store, top_k: int = 4) -> None:
        """Initialize the retriever with a vector store and result count."""
        self.vector_store = vector_store
        self.top_k = top_k

    def retrieve(self, query: str) -> list[Document]:
        """Retrieve candidate chunks for the given query."""
        return self.vector_store.similarity_search(query, k=self.top_k)

    def retrieve_with_scores(self, query: str) -> list[RetrievalResult]:
        """Retrieve candidate chunks with normalized similarity scores."""
        results = self.vector_store.similarity_search_with_score(
            query,
            k=self.top_k,
        )
        retrieval_results = [
            RetrievalResult(document=document, score=self._distance_to_similarity(score))
            for document, score in results
        ]
        return sorted(retrieval_results, key=lambda item: item.score, reverse=True)

    def _distance_to_similarity(self, distance: float) -> float:
        """Convert a FAISS distance into a stable similarity score."""
        return 1.0 / (1.0 + max(float(distance), 0.0))
