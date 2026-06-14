"""Question answering utilities."""

from typing import Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI


ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a course assistant. Answer only from the provided context. "
            "If the context does not contain the answer, say you do not know. "
            "Do not invent facts or use outside knowledge.",
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}",
        ),
    ]
)


class QuestionAnsweringChain:
    """Generate answers from retrieved course context."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        chat_model: Optional[Runnable] = None,
    ) -> None:
        """Initialize the chat model."""
        self.model = chat_model or ChatOpenAI(model=model, temperature=temperature)
        self.chain = ANSWER_PROMPT | self.model

    def answer(self, question: str, documents: list[Document]) -> str:
        """Answer a user question using retrieved context."""
        context = "\n\n".join(
            f"Source: {document.metadata.get('source', 'unknown')}, "
            f"Page: {document.metadata.get('page', 'unknown')}\n"
            f"{document.page_content}"
            for document in documents
        )
        response = self.chain.invoke({"context": context, "question": question})
        return response.content
