"""Contracts between the pipeline stages."""
from typing import List, Protocol


class DocumentProcessor(Protocol):
    async def load(self, url: str) -> List[str]:
        """Download a document and split its text into passages."""


class VectorStore(Protocol):
    async def index(self, url: str, passages: List[str]) -> None:
        """Embed and store a document's passages."""

    async def search(self, url: str, question: str) -> List[str]:
        """Return the passages most relevant to the question, best first."""


class AnswerEngine(Protocol):
    async def answer(self, question: str, passages: List[str]) -> str:
        """Answer the question using only the given passages."""
