"""Connects the stages: load, index, search, answer."""
from dataclasses import dataclass
from typing import List

from claire.interfaces import AnswerEngine, DocumentProcessor, VectorStore


@dataclass(frozen=True)
class Pipeline:
    documents: DocumentProcessor
    store: VectorStore
    engine: AnswerEngine

    async def ask(self, url: str, questions: List[str]) -> List[str]:
        await self.store.index(url, await self.documents.load(url))
        return [
            await self.engine.answer(question, await self.store.search(url, question))
            for question in questions
        ]
