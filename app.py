"""CLAIRE.AI public API skeleton."""
import hmac
from typing import Dict, List

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, HttpUrl

from claire.demo import DemoAnswerEngine, DemoDocumentProcessor, DemoVectorStore
from claire.pipeline import Pipeline
from claire.settings import settings

MAX_QUESTIONS = 50

app = FastAPI(title="CLAIRE.AI", description="Public skeleton with placeholder answers")
security = HTTPBearer()
pipeline = Pipeline(DemoDocumentProcessor(), DemoVectorStore(), DemoAnswerEngine())


class AskRequest(BaseModel):
    documents: HttpUrl
    questions: List[str] = Field(min_length=1, max_length=MAX_QUESTIONS)


class AskResponse(BaseModel):
    answers: List[str]


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> None:
    if not hmac.compare_digest(credentials.credentials.encode(), settings.bearer_token.encode()):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid authentication token")


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "healthy"}


@app.post("/api/v1/ask", response_model=AskResponse, dependencies=[Depends(verify_token)])
async def ask(request: AskRequest) -> AskResponse:
    return AskResponse(answers=await pipeline.ask(str(request.documents), request.questions))
