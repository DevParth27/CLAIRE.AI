import os

TOKEN = "test-token-for-automated-tests"
os.environ["BEARER_TOKEN"] = TOKEN

from fastapi.testclient import TestClient

from app import app
from claire.demo import DEMO_ANSWER

client = TestClient(app)
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
URL = "https://example.com/policy.pdf"


def ask(questions, headers=HEADERS):
    return client.post("/api/v1/ask", json={"documents": URL, "questions": questions}, headers=headers)


def test_returns_one_answer_per_question():
    response = ask(["First?", "Second?"])

    assert response.status_code == 200
    assert response.json() == {"answers": [DEMO_ANSWER, DEMO_ANSWER]}


def test_rejects_wrong_token():
    assert ask(["First?"], {"Authorization": "Bearer wrong"}).status_code == 401


def test_rejects_too_many_questions():
    assert ask(["q"] * 51).status_code == 422


def test_health():
    assert client.get("/health").json() == {"status": "healthy"}
