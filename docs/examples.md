# Examples

Tasks from start to finish. Each server runs one model, and the
[Python client](https://vasilypht.github.io/anybatch/python-client/), `pip install anybatch-client`, calls it.

| Page | What it shows |
|---|---|
| [Serve YOLO as an API](serve-yolo.md) | Count people in a photo, go through a folder, find objects in a video |
| [PaddleOCR as an API](serve-paddleocr.md) | Read a receipt, a PDF, and an archive of scans |
| [Embeddings and reranking for search](semantic-search.md) | Search by meaning, also from OpenAI's client and LangChain |
| [Serve a PyTorch model](serve-pytorch.md) | A network of your own with batching |

Two shorter ones follow.

## Find names and places in a text

```bash
anybatch serve transformers --weights dslim/bert-base-NER
```

```python
from anybatch_client import Client

client = Client("http://localhost:8000")

for entity in client.ner("Anna lives in Berlin").entities:
    print(entity.label, entity.text)  # PER Anna, then LOC Berlin
```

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
