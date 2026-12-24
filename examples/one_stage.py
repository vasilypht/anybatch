"""A model with one stage: write ``load`` and a batched ``forward``.

Run it, no weights needed::

    uv run python examples/one_stage.py
"""

import asyncio
from typing import override

import anybatch as ab


class Sentiment(ab.Model[str]):
    """Toy classifier that counts words instead of running a network."""

    task = "classify"

    @override
    def load(self) -> None:
        """Prepare the word list; a real model reads its weights here."""
        self.positive: set[str] = {"good", "great", "fast"}

    @ab.batched(max_batch_size=32, max_wait_ms=5)
    def forward(self, texts: list[str]) -> list[dict[str, object]]:
        """Classify a batch of texts.

        Parameters
        ----------
        texts : list[str]
            Texts of different requests.

        Returns
        -------
        list[dict[str, object]]
            Label and batch size for each text.
        """
        results: list[dict[str, object]] = []
        for text in texts:
            is_positive = not self.positive.isdisjoint(text.lower().split())
            results.append({"label": "positive" if is_positive else "negative", "batch": len(texts)})
        return results


async def main() -> None:
    """Send three requests at once and print what each one got."""
    async with ab.Engine(Sentiment()) as engine:
        texts = ["A great library", "It never works", "Good and fast"]
        for result in await asyncio.gather(*(engine.infer(text) for text in texts)):
            print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
