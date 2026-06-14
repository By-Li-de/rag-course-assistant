"""Demo question answering utilities."""

import re

from langchain_core.documents import Document


DEMO_EMPTY_ANSWER = "No relevant information was found in the uploaded documents."
DEMO_PREFIX = "This is a demo answer generated from retrieved document chunks."


class DemoQuestionAnsweringChain:
    """Generate simple answers from retrieved chunks without an external LLM."""

    def answer(self, question: str, documents: list[Document]) -> str:
        """Answer by summarizing the most relevant retrieved chunks."""
        if not documents:
            return DEMO_EMPTY_ANSWER

        summaries = [self._summarize_document(document) for document in documents[:3]]
        summaries = [summary for summary in summaries if summary]

        if not summaries:
            return DEMO_EMPTY_ANSWER

        return f"{DEMO_PREFIX}\n\n" + "\n\n".join(summaries)

    def _summarize_document(self, document: Document) -> str:
        """Create a short extractive summary from one document chunk."""
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        page_label = page + 1 if isinstance(page, int) else "unknown"
        text = self._clean_text(document.page_content)
        sentences = self._select_sentences(text)

        if not sentences:
            return ""

        return f"From {source}, page {page_label}: {' '.join(sentences)}"

    def _clean_text(self, text: str) -> str:
        """Normalize whitespace in chunk text."""
        return re.sub(r"\s+", " ", text).strip()

    def _select_sentences(self, text: str, max_sentences: int = 2) -> list[str]:
        """Select the first sentences from retrieved text."""
        sentences = re.split(r"(?<=[.!?])\s+", text)
        selected = [sentence.strip() for sentence in sentences if sentence.strip()]

        if selected:
            return selected[:max_sentences]

        return [text[:600]] if text else []
