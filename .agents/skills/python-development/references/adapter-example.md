# A replaceable retriever

The context builder needs source identifiers and text in relevance order. Define those requirements alongside the application code that consumes them.

```python
"""Retrieval contract used by the context builder, independent of the engine."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Passage:
    """A retrieved piece of text with the source it came from.

    Attributes
    ----------
    source_id : str
        Stable identifier of the source document, used in citations.
    text : str
        The passage text as indexed.
    """

    source_id: str
    text: str


class RetrievalUnavailable(Exception):
    """The search backend could not complete the request due to an availability failure."""


class Retriever(Protocol):
    """A search backend the context builder can use; adapters implement it."""

    async def search(self, query: str, *, limit: int) -> list[Passage]:
        """Search the backend for passages matching `query`.

        Parameters
        ----------
        query : str
            Search text as entered by the user.
        limit : int
            Maximum number of passages to return; must be positive.

        Returns
        -------
        list[Passage]
            Up to `limit` passages, best match first. Empty when the search
            completed and found nothing, which is not an error.

        Raises
        ------
        RetrievalUnavailable
            If the backend times out or is unavailable.
        """
        ...


async def build_context(query: str, retriever: Retriever) -> str:
    """Build the model context for `query` from the top three passages.

    Parameters
    ----------
    query : str
        Search text as entered by the user.
    retriever : Retriever
        The adapter chosen at application startup.

    Returns
    -------
    str
        One ``[source_id] text`` block per passage, separated by blank lines;
        empty when the search found nothing.

    Raises
    ------
    RetrievalUnavailable
        Propagated from `retriever` when the backend is unavailable.
    """
    passages = await retriever.search(query, limit=3)
    return "\n\n".join(f"[{passage.source_id}] {passage.text}" for passage in passages)
```

A Qdrant adapter translates the search response into passages. A BM25 adapter can resolve ranked document indices against its corpus and produce passages with the same source identifiers. Construct the chosen adapter at application startup and pass it to `build_context()`.

Catch the provider's documented timeout and availability exceptions in the adapter and use `raise RetrievalUnavailable("Search backend unavailable") from exc`. Let the error propagate through `build_context()` so the application can report an outage. Reserve an empty result for a search that completed successfully.

Run these contract cases against each adapter using a controlled backend.

| Backend behavior | Expected outcome |
| --- | --- |
| Returns ranked hits | Preserve their order and source IDs up to the requested limit. |
| Completes with no hits | `search()` returns `[]` and `build_context()` returns an empty string. |
| Times out or reports an outage | `build_context()` propagates `RetrievalUnavailable` with the provider error as its cause. |

Compare retrieval quality on labeled queries when choosing between engines.
