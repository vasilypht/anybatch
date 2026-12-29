# Embeddings and reranking for search

Search by meaning, for a site or for RAG, takes two models: one turns texts into vectors to find
candidates quickly, the other reads the question together with each candidate and puts the best first.
Each has a server of its own:

```bash
pip install "anybatch[embeddings,rerank]" anybatch-client

anybatch serve embeddings --weights intfloat/multilingual-e5-small --port 8000 \
  --prompts '{"query": "query: ", "passage": "passage: "}'
```

```bash
anybatch serve rerank --weights BAAI/bge-reranker-v2-m3 --port 8001
```

E5 expects `query: ` or `passage: ` before a text, hence `--prompts`. Other models
[have other prompts](presets.md#prompts), or none.

## Find candidates

```python
from anybatch_client import Client

embedder = Client("http://localhost:8000")
reranker = Client("http://localhost:8001")

notes = ["The bakery opens at 8", "Wi-Fi password: croissant", "Oven repair is on Tuesday"]
vectors = [note.embedding for note in embedder.embeddings_many(notes, prompt_name="passage")]


def search(question: str, count: int) -> list[str]:
    query = embedder.embeddings(question, prompt_name="query").embedding
    scores = [sum(a * b for a, b in zip(query, vector)) for vector in vectors]
    best = sorted(range(len(notes)), key=scores.__getitem__, reverse=True)
    return [notes[index] for index in best[:count]]


print(search("how do I get online?", 1))  # ['Wi-Fi password: croissant']
```

With more than some thousands of texts, keep the vectors in a database, such as PostgreSQL with pgvector
or Qdrant.

## Put the best first

Ask the search for more than you need, usually 20 to 100, and let the reranker choose:

```python
question = "When will the oven be fixed?"
candidates = search(question, 20)
ranking = reranker.rerank(question, candidates, top_n=1)
print(candidates[ranking.results[0].index])  # Oven repair is on Tuesday
```

## Use it from OpenAI's client, LangChain, or Cohere's client

`/v1/embeddings` answers like OpenAI's API:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
client.embeddings.create(model="embeddings", input=notes, extra_body={"prompt_name": "passage"})
```

LangChain by default sends numbers of tokens instead of texts, which only OpenAI's models understand.
Turn that off:

```python
from langchain_openai import OpenAIEmbeddings

passages = OpenAIEmbeddings(
    model="embeddings",
    base_url="http://localhost:8000/v1",
    api_key="none",
    check_embedding_ctx_length=False,
    model_kwargs={"extra_body": {"prompt_name": "passage"}},
)
passages.embed_documents(notes)
```

`/v1/rerank` takes the request of Cohere and Jina:

```python
import cohere

client = cohere.Client("none", base_url="http://localhost:8001")
client.rerank(model="rerank", query="When will the oven be fixed?", documents=notes, top_n=1)
```

If the server has [API keys](production.md#api-keys), put one in place of `none`.

## Make it faster

On an NVIDIA GPU, start small models with 16-bit floats and compiled:

```bash
anybatch serve embeddings --weights intfloat/multilingual-e5-small --half --compile \
  --prompts '{"query": "query: ", "passage": "passage: "}'
```

With `--half` already on, `--compile` gave [1.4 to 2.1 times more answers](batching.md#compiled-networks) for this model
and 1.2 to 2 times more for a small reranker, `ms-marco-MiniLM-L6-v2`. The start takes 9 to 16 seconds instead of 3 to
5. Large models, such as `bge-reranker-v2-m3`, have not been measured with it.
