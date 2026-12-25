"""A loaded model, the current parameters, and running inputs through them."""

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from pydantic import ValidationError

from anybatch.console.inputs import InputReader, Item
from anybatch.engine import Engine
from anybatch.errors import InvalidInputError
from anybatch.loading import from_text
from anybatch.server.entries import data_entry, encode_json, entry_head

# Enough to fill batches, and below max_pending of the engine.
_CONCURRENCY = 128


@dataclass(frozen=True, slots=True)
class Result:
    """What came out for one input.

    Attributes
    ----------
    index : int
        Position of the input among those that were sent together.
    item : Item
        The input.
    entry : Mapping[str, object]
        Entry of ``data`` as the HTTP API returns it. After an error, it has
        ``error`` with the message.
    error : Exception | None
        Why the input failed.
    """

    index: int
    item: Item
    entry: Mapping[str, object]
    error: Exception | None = None

    def to_json(self) -> str:
        """Write the result as one line of a JSONL file.

        Returns
        -------
        str
            The entry without a line break at the end. If the input came from
            a file, its path is under ``file``.
        """
        entry = dict(self.entry)
        if self.item.path is not None:
            _ = entry.setdefault("file", str(self.item.path))
        return json.dumps(entry, ensure_ascii=False)


@dataclass(frozen=True, slots=True)
class Summary:
    """How a run went.

    Attributes
    ----------
    count : int
        Number of inputs.
    failed : int
        How many of them failed.
    seconds : float
        Time from the first input to the last result.
    """

    count: int
    failed: int
    seconds: float


@dataclass(slots=True)
class Session:
    """A model that a person works with.

    Attributes
    ----------
    engine : Engine[object]
        Engine of the model. The caller starts and stops it.
    name : str
        Name of the model.
    params : dict[str, object]
        Parameters that differ from the defaults; change them with :meth:`set`.
    reader : InputReader
        Reads inputs for the model.
    """

    engine: Engine[object]
    name: str
    params: dict[str, object] = field(default_factory=dict)
    reader: InputReader = field(init=False)

    def __post_init__(self) -> None:
        """Find out what the model takes."""
        self.reader = InputReader(self.engine.parser, self.engine.model.input_type)

    @property
    def task(self) -> str:
        """Task of the model."""
        return self.engine.model.task

    def set(self, values: Mapping[str, str]) -> None:
        """Change parameters, all of them or none.

        Parameters
        ----------
        values : Mapping[str, str]
            Text by name. ``"0,5"`` is a list where the model takes one.

        Raises
        ------
        InvalidInputError
            If one is unknown or wrong.
        """
        params_type = self.engine.model.params_type
        fields = params_type.model_fields
        parsed = {
            name: from_text(value, fields[name].annotation) if name in fields else value
            for name, value in values.items()
        }
        changed = {**self.params, **parsed}
        try:
            _ = params_type.model_validate(changed)
        except ValidationError as exc:
            # A required parameter that is not set yet is not a reason to
            # refuse this one; the model asks for it when it runs.
            problems = [
                f"{'.'.join(map(str, item['loc']))}: {item['msg']}".removeprefix(": ")
                for item in exc.errors(include_input=False, include_url=False)
                if item["type"] != "missing" or item["loc"][0] in parsed
            ]
            if problems:
                known = ", ".join(fields) or "none"
                raise InvalidInputError(f"{'; '.join(problems)}. Parameters of the model: {known}.") from exc
        self.params = changed

    def reset(self, names: Sequence[str] = ()) -> None:
        """Return parameters to their defaults.

        Parameters
        ----------
        names : Sequence[str]
            Which ones; all if empty.

        Raises
        ------
        InvalidInputError
            If the model has no such parameter.
        """
        unknown = set(names) - self.engine.model.params_type.model_fields.keys()
        if unknown:
            raise InvalidInputError(f"The model has no parameter {', '.join(sorted(unknown))}.")
        for name in names or list(self.params):
            _ = self.params.pop(name, None)

    async def run(self, items: Sequence[Item], on_result: Callable[[Result], None]) -> Summary:
        """Run inputs, batched together where the model allows it.

        Unlike the inputs of an HTTP request, they fail one by one: a broken
        photo does not spoil a folder. Results are handed over as soon as
        those before them are there and are not kept, so the number of inputs
        is not limited by memory.

        Parameters
        ----------
        items : Sequence[Item]
            The inputs.
        on_result : Callable[[Result], None]
            Called for each input, in their order.

        Returns
        -------
        Summary
            Counts and time.
        """
        params = dict(self.params)
        started_at = time.monotonic()
        failed = 0
        running: deque[asyncio.Task[Result]] = deque()

        async def hand_over() -> None:
            """Wait for the oldest input and pass its result on."""
            nonlocal failed
            result = await running[0]
            _ = running.popleft()
            failed += result.error is not None
            on_result(result)

        try:
            for index, item in enumerate(items):
                if len(running) == _CONCURRENCY:
                    await hand_over()
                running.append(asyncio.create_task(self._run_one(index, item, params)))
            while running:
                await hand_over()
        finally:
            for task in running:
                _ = task.cancel()
            _ = await asyncio.gather(*running, return_exceptions=True)
        return Summary(len(items), failed, time.monotonic() - started_at)

    async def _run_one(self, index: int, item: Item, params: Mapping[str, object]) -> Result:
        """Run one input.

        Parameters
        ----------
        index : int
            Position of the input.
        item : Item
            The input.
        params : Mapping[str, object]
            Parameters of the run.

        Returns
        -------
        Result
            Its result or error.
        """
        try:
            answer = await self.engine.infer(item.read(), params)
            entry: dict[str, object] = json.loads(encode_json(data_entry(index, self.task, answer.output)))
        except Exception as exc:
            # Whatever the model raises must not end the session.
            message = str(exc) or type(exc).__name__
            return Result(index, item, {**entry_head(index, self.task), "error": {"message": message}}, exc)
        return Result(index, item, entry)
