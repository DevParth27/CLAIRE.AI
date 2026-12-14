# CLAIRE.AI

**Clause-Aware Intelligent Retrieval Engine.** Ask plain-language questions about insurance policies and other long documents, and get answers based on the document's own text.

**[Try the live demo](https://devparth27.github.io/claire-ai-demo/)**: pick a question and see the clause that answers it. It uses saved answers from the full version.

> **This is a public showcase.** It has the architecture, the API and a runnable skeleton with placeholder logic. The full engine (document processing, search and prompting) is in a private repository.

## The problem

Insurance policies are long and full of legal terms. Finding one detail, such as a waiting period or a room rent limit, can mean reading dozens of pages. CLAIRE.AI finds the relevant clauses and answers from them.

## What the full version does

- **Reads many formats:** PDF, Word, PowerPoint, Excel, CSV and text, from a URL
- **Runs locally:** Qwen 2.5 writes the answers and EmbeddingGemma powers the search, both through [Ollama](https://ollama.com), so document text never goes to a cloud AI service
- **Understands policy language:** search gives extra weight to insurance terms and time periods
- **Stays grounded:** the model is told to use only the retrieved clauses, and to say so when the answer isn't there
- **Handles batches:** up to 50 questions per request, with document and answer caching
- **Ships in Docker,** with an automated test suite

## Architecture

```mermaid
flowchart LR
    U[Client] -->|Document URL + questions| API[FastAPI service]
    API --> P[Extract and chunk text]
    P --> E[Embed with EmbeddingGemma]
    E --> V[(In-memory index)]
    API -->|Question| S[Find best clauses]
    V --> S
    S --> L[Answer with Qwen 2.5]
    L -->|Answers as JSON| U
```

Each stage sits behind a small interface in [`claire/interfaces.py`](claire/interfaces.py), so a model or search method can be replaced without touching the API.

## Example from the full version

Asked about a 24-page public health insurance prospectus:

| Question | Answer |
|---|---|
| What is the waiting period for pre-existing diseases? | Thirty six (36) months of continuous coverage after the date of inception of the first policy with the insurer. |
| What is the waiting period for cataract surgery? | Two years. |
| Does this policy cover damage to my car? | This information is not mentioned in the provided document. |

## Engineering decisions

- **Local models instead of a cloud API:** keeps documents private and removes per-question cost. The trade-off is speed, at about 25 seconds per question on an Apple M5 laptop.
- **Small, ranked context:** only the 10 best-matching passages are considered for each question, not the whole document.
- **Errors are never cached:** a failed answer is retried next time instead of being repeated.
- **Fails safely:** the app won't start without an access token.

## Run the skeleton

It returns placeholder answers and needs no AI model.

```bash
cp .env.example .env          # then set BEARER_TOKEN, e.g. from: openssl rand -hex 32
docker build -t claire-ai-demo .
docker run --rm -p 8000:8000 --env-file .env claire-ai-demo
```

```bash
curl http://localhost:8000/api/v1/ask \
  -H "Authorization: Bearer YOUR_TOKEN" -H "Content-Type: application/json" \
  -d '{"documents": "https://example.com/policy.pdf", "questions": ["What is the grace period?"]}'
```

Interactive API docs are at http://localhost:8000/docs.

## Tech stack

Python 3.11 · FastAPI · Ollama · Qwen 2.5 · EmbeddingGemma · NumPy · Docker · pytest

## License

All rights reserved. You're welcome to read this code to evaluate my work, but not to reuse it. See [LICENSE](LICENSE).

## Author

**Parth Upadhye** · [@DevParth27](https://github.com/DevParth27)

Recruiters and interviewers: I'm happy to demo the full version.
