"""Vector store setup utilities."""

from pathlib import Path
from typing import Optional, Union

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


class VectorStoreManager:
    """Manage vector store creation and access."""

    def __init__(
        self,
        persist_dir: Union[str, Path],
        embedding_model: str = "text-embedding-3-small",
        embeddings: Optional[Embeddings] = None,
    ) -> None:
        """Initialize the manager with storage and embedding settings."""
        self.persist_dir = Path(persist_dir)
        self.embedding_model = embedding_model
        self.embeddings = embeddings

    def _embeddings(self) -> Embeddings:
        """Create or return an embeddings client."""
        if self.embeddings is not None:
            return self.embeddings
        return OpenAIEmbeddings(model=self.embedding_model)

    def exists(self) -> bool:
        """Return whether a saved FAISS index exists."""
        return (self.persist_dir / "index.faiss").exists() and (
            self.persist_dir / "index.pkl"
        ).exists()

    def build(self, chunks: list[Document]) -> FAISS:
        """Build or update the vector store from document chunks."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        vector_store = FAISS.from_documents(chunks, self._embeddings())
        vector_store.save_local(str(self.persist_dir))
        return vector_store

    def load(self) -> FAISS:
        """Load an existing vector store."""
        if not self.exists():
            raise FileNotFoundError("Vector store does not exist.")

        return FAISS.load_local(
            str(self.persist_dir),
            self._embeddings(),
            allow_dangerous_deserialization=True,
        )
