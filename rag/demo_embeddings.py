"""Local embeddings for demo mode."""

import hashlib
import re

from langchain_core.embeddings import Embeddings


class DemoEmbeddings(Embeddings):
    """Create deterministic local embeddings without external API calls."""

    def __init__(self, size: int = 384) -> None:
        """Initialize the embedding dimensions."""
        self.size = size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple documents."""
        return [self._embed_text(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query."""
        return self._embed_text(text)

    def _embed_text(self, text: str) -> list[float]:
        """Convert text into a normalized hashing vector."""
        vector = [0.0] * self.size
        tokens = re.findall(r"\b\w+\b", text.lower())

        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.size
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            return vector

        return [value / norm for value in vector]
