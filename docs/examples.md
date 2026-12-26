# Examples

Small tasks from start to finish. Each server runs one model, and the
[Python client](https://vasilypht.github.io/anybatch/python-client/), `pip install anybatch-client`, calls it.

## Count people in a photo

```bash
anybatch serve yolo11n.pt
```

```python
from anybatch_client import Client

client = Client("http://localhost:8000")

photo = client.detect("street.jpg", conf=0.5)
print(sum(item.label == "person" for item in photo.detections))  # 4
```

## Search by meaning

E5 expects `query: ` or `passage: ` before a text:

```bash
anybatch serve embeddings --weights intfloat/multilingual-e5-small \
  --prompts '{"query": "query: ", "passage": "passage: "}'
```

```python
notes = ["The bakery opens at 8", "Wi-Fi password: croissant", "Oven repair is on Tuesday"]

question = client.embeddings("how do I get online?", prompt_name="query").embedding
answers = client.embeddings_many(notes, prompt_name="passage")


def similarity(index: int) -> float:
    return sum(a * b for a, b in zip(question, answers[index].embedding))


print(notes[max(range(len(notes)), key=similarity)])  # Wi-Fi password: croissant
```

## Pick the best answers from what a search found

A reranker reads the question together with each text. The `notes` are those of the example above:

```bash
anybatch serve rerank --weights BAAI/bge-reranker-v2-m3
```

```python
ranking = client.rerank("When will the oven be fixed?", notes, top_n=1)
print(notes[ranking.results[0].index])  # Oven repair is on Tuesday
```

## Find names and places in a text

```bash
anybatch serve transformers --weights dslim/bert-base-NER
```

```python
for entity in client.ner("Anna lives in Berlin").entities:
    print(entity.label, entity.text)  # PER Anna, then LOC Berlin
```

## Read an archive of scans overnight

```bash
anybatch serve paddleocr --jobs-dir ./jobs
```

```python
from pathlib import Path

job = client.submit("ocr", sorted(Path("scans").glob("*.png")))
texts = [page.text if page else "unreadable" for page in job.wait().results]
```

Such a [background job](background-jobs.md) lets
other requests go first and survives a restart of the server.

## Predict which customers are about to leave

Say you trained a scikit-learn model that tells which customers are about to leave. Describe one
customer, load the model, and predict for a list:

```python
# churn.py
import anybatch as ab
import joblib
import pandas as pd
from pydantic import BaseModel


class Customer(BaseModel):
    plan: str
    months: int
    support_calls: int


class Churn(ab.Model):
    task = "churn"

    def load(self) -> None:
        self.model = joblib.load("churn.joblib")

    @ab.batched(max_batch_size=256, max_wait_ms=0)
    def forward(self, customers: list[Customer]) -> list[float]:
        table = pd.DataFrame([customer.model_dump() for customer in customers])
        return self.model.predict_proba(table)[:, 1].round(2).tolist()
```

```bash
anybatch serve churn.py
curl localhost:8000/v1/churn -H "Content-Type: application/json" \
  -d '{"input": {"plan": "basic", "months": 2, "support_calls": 5}}'
```

```json
{"data": [{"index": 0, "object": "churn", "output": 0.98}], "usage": {"inputs": 1}}
```

Clients send one customer each, and `forward` gets many: 200 requests sent at once were answered in 7
batches. A wrong field gets a clear 400, `months: Input should be a valid integer`, and never
reaches the model.

[Writing a model](writing-models.md) goes on from here: parameters of a request, and models of several
steps.
