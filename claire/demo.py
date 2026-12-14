"""Placeholder stages. The real implementations are private."""
from typing import Dict, List

DEMO_ANSWER = "Demo response: the public version does not include the answer engine."


class DemoDocumentProcessor:
    async def load(self, url: str) -> List[str]:
        return [f"Placeholder passage for {url}"]


class DemoVectorStore:
    def __init__(self) -> None:
        self._documents: Dict[str, List[str]] = {}

    async def index(self, url: str, passages: List[str]) -> None:
        self._documents = {**self._documents, url: passages}

    async def search(self, url: str, question: str) -> List[str]:
        return self._documents[url]


class DemoAnswerEngine:
    async def answer(self, question: str, passages: List[str]) -> str:
        return DEMO_ANSWER
