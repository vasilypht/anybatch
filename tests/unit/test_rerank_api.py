"""The endpoint of rerankers, which also takes the body of Cohere's and Jina's APIs."""

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import override

import httpx
import pytest
from pydantic import BaseModel, Field
from server_modes import ServeHttp

from anybatch import Engine, Model, Params, batched
from anybatch.server.app import ServerSettings
from anybatch.server.backend import LocalBackend
from anybatch.server.metrics import ServerMetrics
from anybatch.server.sqlite_jobs import SqliteJobStore

pytestmark = pytest.mark.anyio


class Search(BaseModel):
    query: str
    documents: list[str] = Field(min_length=1)


class TopN(Params):
    top_n: int | None = None


class SharedWords(Model[Search, TopN]):
    """A reranker of one's own: counts the words that a document shares with the query."""

    task = "rerank"

    @batched(max_wait_ms=0)
    def forward(self, pairs: list[tuple[str, str]]) -> list[int]:
        return [len(set(query.split()) & set(document.split())) for query, document in pairs]

    @override
    async def run(self, item: Search, params: TopN) -> dict[str, object]:
        scores = await self.forward.map([(item.query, document) for document in item.documents])
        self.count_tokens(len(scores))
        order = sorted(range(len(scores)), key=lambda index: -scores[index])[: params.top_n]
        return {"results": [{"index": index, "relevance_score": scores[index]} for index in order]}


@pytest.fixture
async def client(serve_http: ServeHttp, tmp_path: Path) -> AsyncGenerator[httpx.AsyncClient, None]:
    metrics = ServerMetrics()
    backend = LocalBackend(Engine(SharedWords()), metrics, SqliteJobStore(tmp_path, "words"))
    async with serve_http(backend, ServerSettings(model_name="words")) as client:
        yield client


SEARCH = {"query": "red fox", "documents": ["a dog", "a red fox", "a red car"]}
RANKING = [{"index": 1, "relevance_score": 2}, {"index": 2, "relevance_score": 1}]


async def test_query_and_documents_give_results_without_data(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/rerank", json={"model": "words", **SEARCH, "top_n": 2})
    body = response.json()
    assert response.status_code == 200, body
    assert body.keys() == {"id", "object", "created", "model", "results", "usage", "timings"}
    assert (body["object"], body["model"], body["results"]) == ("list", "words", RANKING)
    assert body["usage"] == {"inputs": 1, "prompt_tokens": 3, "total_tokens": 3}


async def test_input_works_as_for_other_models(client: httpx.AsyncClient) -> None:
    other = {"query": "dog", "documents": ["a dog"]}
    body = (await client.post("/v1/rerank", json={"input": [SEARCH, other], "top_n": 2})).json()
    assert "results" not in body
    assert [entry["results"] for entry in body["data"]] == [RANKING, [{"index": 0, "relevance_score": 1}]]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"query": "q"}, "documents: Field required"),
        ({"documents": ["a"]}, "query: Field required"),
        ({"query": "q", "documents": []}, "documents: List should have at least 1 item"),
        ({**SEARCH, "top": 1}, "top: Extra inputs are not permitted"),
        ({**SEARCH, "model": "other"}, "Model 'other' is not served here"),
        ({"input": SEARCH, "query": "q"}, "query: Extra inputs are not permitted"),
        ({"top_n": 1}, '"input" field'),
    ],
)
async def test_wrong_body_is_explained(client: httpx.AsyncClient, body: object, message: str) -> None:
    response = await client.post("/v1/rerank", json=body)
    assert response.status_code in (400, 404)
    assert message in response.json()["error"]["message"]


async def test_background_job_takes_the_same_body(client: httpx.AsyncClient) -> None:
    job = (await client.post("/v1/rerank", json={**SEARCH, "top_n": 2, "background": True})).json()
    while job["finished"] is None:
        job = (await client.get(f"/v1/jobs/{job['id']}")).json()
    assert job["data"][0]["results"] == RANKING


async def test_documentation_shows_both_forms(client: httpx.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()
    content = schema["paths"]["/v1/rerank"]["post"]["requestBody"]["content"]["application/json"]
    for example in content["examples"].values():
        assert (await client.post("/v1/rerank", json=example["value"])).status_code == 200
