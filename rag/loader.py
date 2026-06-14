"""Document loading utilities."""

from pathlib import Path
from typing import Iterable, Union

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


class PDFReadError(RuntimeError):
    """Raised when a PDF cannot be loaded."""


def save_uploaded_pdfs(uploaded_files: Iterable, data_dir: Union[str, Path]) -> list[Path]:
    """Save uploaded PDF files and return their local paths."""
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for uploaded_file in uploaded_files:
        filename = Path(uploaded_file.name).name
        if not filename.lower().endswith(".pdf"):
            continue

        file_path = target_dir / filename
        file_path.write_bytes(uploaded_file.getbuffer())
        saved_paths.append(file_path)

    return saved_paths


class DocumentLoader:
    """Load course documents from PDF files."""

    def __init__(self, file_paths: Iterable[Union[str, Path]]) -> None:
        """Initialize the loader with PDF paths."""
        self.file_paths = [Path(file_path) for file_path in file_paths]

    def load(self) -> list[Document]:
        """Load PDF pages as LangChain documents."""
        documents: list[Document] = []

        for file_path in self.file_paths:
            try:
                loader = PyPDFLoader(str(file_path))
                loaded_pages = loader.load()
            except Exception as exc:
                raise PDFReadError(f"Unable to read PDF: {file_path.name}") from exc

            for document in loaded_pages:
                document.metadata["source"] = file_path.name
                documents.append(document)

        return documents
