"""What a model class may look like and which mistakes are caught early."""

from collections.abc import Sequence
from typing import override

import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from anybatch import Engine, Image, InvalidInputError, Model, Params, batched
from anybatch.inputs import build_parser


class Threshold(Params):
    min_score: float = 0.5


class Echo(Model[str, Threshold]):
    task = "predict"

    @batched(max_batch_size=3)
    def forward(self, batch: list[str]) -> list[str]:
        return batch


def test_params_type_comes_from_the_type_argument() -> None:
    assert Echo.params_type is Threshold


def test_params_type_and_stages_are_inherited() -> None:
    class Child(Echo):
        @batched()
        def second(self, batch: list[int]) -> list[int]:
            return batch

    assert Child.params_type is Threshold
    assert set(Child.stages()) == {"forward", "second"}
    assert Child.stages()["forward"].config.max_batch_size == 3


def test_overridden_stage_uses_the_new_limits() -> None:
    class Child(Echo):
        @batched(max_batch_size=7)
        @override
        def forward(self, batch: list[str]) -> list[str]:
            return [item * 2 for item in batch]

    assert Child.stages()["forward"].config.max_batch_size == 7
    assert Child().forward.direct(["a"]) == ["aa"]


def test_plain_override_of_a_stage_is_rejected() -> None:
    with pytest.raises(TypeError, match="Child.forward overrides a batched method"):

        class Child(Echo):
            @override
            def forward(self, batch: list[str]) -> list[str]:  # pyright: ignore[reportIncompatibleVariableOverride]
                return batch


def test_async_stage_is_rejected() -> None:
    with pytest.raises(TypeError, match="plain def"):

        @batched()  # pyright: ignore[reportArgumentType] - the mistake under test
        async def forward(self: object, batch: list[str]) -> list[str]:
            return batch


@pytest.mark.parametrize("name", ["", "Detect", "a/b", "1d"])
def test_task_must_fit_in_a_url(name: str) -> None:
    with pytest.raises(TypeError, match="task must match"):
        _ = type("Bad", (Model,), {"task": name})


def test_engine_rejects_a_model_without_task() -> None:
    class NoTask(Model):
        @batched()
        def forward(self, batch: list[object]) -> list[object]:
            return batch

    with pytest.raises(TypeError, match="NoTask has no task"):
        _ = Engine(NoTask())


def test_engine_rejects_a_run_without_parameters() -> None:
    class Short(Model):
        task = "predict"

        @override
        async def run(self, item: str) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
            return item

    with pytest.raises(TypeError, match=r"Short.run must take two arguments"):
        _ = Engine(Short())


def test_engine_rejects_a_model_with_nothing_to_run() -> None:
    class Undecorated(Model):
        task = "predict"

        def forward(self, batch: list[object]) -> list[object]:
            return batch

    with pytest.raises(TypeError, match="forward method decorated with @batched"):
        _ = Engine(Undecorated())


@pytest.mark.anyio
async def test_stage_outside_an_engine_explains_what_to_do() -> None:
    with pytest.raises(RuntimeError, match=r"forward\.direct"):
        _ = await Echo().forward("a")


type Row = list[float]
type Batch[T] = list[T]
type Photo = Image
type Limits = Threshold


def test_input_type_comes_from_forward() -> None:
    class Rows(Model):
        @batched()
        def forward(self, rows: list[Row]) -> list[float]:
            return [sum(row) for row in rows]

    class Aliased(Model):
        @batched()
        def forward(self, rows: Batch[str]) -> list[str]:
            return rows

    assert Rows.input_type is Row
    assert Rows.params_type is Params
    assert Aliased.input_type is str


def test_types_come_from_run_when_the_model_has_one() -> None:
    class Prepared(Model):
        @batched()
        def forward(self, batch: list[bytes]) -> list[bytes]:
            return batch

        @override
        async def run(self, text: str, limits: Limits | None) -> bytes:
            return await self.forward(text.encode())

    assert Prepared.input_type is str
    assert Prepared.params_type is Threshold


def test_child_with_a_new_run_changes_the_types() -> None:
    class Parent(Model):
        @batched()
        def forward(self, batch: list[str]) -> list[str]:
            return batch

    class Child(Parent):
        @override
        async def run(self, number: int, params: Threshold) -> str:
            return await self.forward(str(number))

    assert (Parent.input_type, Parent.params_type) == (str, Params)
    assert (Child.input_type, Child.params_type) == (int, Threshold)


def test_brackets_accept_an_alias_of_a_params_class() -> None:
    class Aliased(Model[Row, Limits]):
        pass

    assert (Aliased.input_type, Aliased.params_type) == (Row, Threshold)


def test_parameters_may_be_missing_from_the_brackets() -> None:
    class Partial(Model[str]):
        @override
        async def run(self, item: str, params: Threshold) -> str:
            return item

    assert Partial.params_type is Threshold


def test_model_without_annotations_takes_anything() -> None:
    class Untyped(Model):
        @override
        async def run(self, item, params):  # noqa: ANN001, ANN201
            return item

    assert (Untyped.input_type, Untyped.params_type) == (object, Params)


@pytest.mark.anyio
async def test_input_and_params_are_checked_by_the_signature() -> None:
    class Scorer(Model):
        task = "classify"

        @override
        async def run(self, row: Row, params: Threshold) -> bool:
            return sum(row) >= params.min_score

    async with Engine(Scorer()) as engine:
        assert (await engine.infer(["1", 2], {"min_score": 3})).output is True
        with pytest.raises(InvalidInputError, match="valid list"):
            _ = await engine.infer("text")


def test_alias_of_an_image_is_decoded() -> None:
    class Photos(Model):
        @batched()
        def forward(self, photos: list[Photo]) -> list[int]:
            return [photo.size for photo in photos]

    assert build_parser(Photos.input_type).is_heavy


def test_engine_rejects_brackets_that_contradict_forward() -> None:
    class Wrong(Model[str]):
        task = "predict"

        @batched()
        def forward(self, batch: list[Row]) -> list[Row]:
            return batch

    with pytest.raises(TypeError, match="Wrong declares str as its input_type, but forward takes Row"):
        _ = Engine(Wrong())


def test_engine_rejects_brackets_that_contradict_run() -> None:
    class Other(Params):
        top_k: int = 5

    class Wrong(Model[str, Threshold]):
        task = "predict"

        @override
        async def run(self, item: str, params: Other) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
            return item

    with pytest.raises(TypeError, match="declares Threshold as its params_type, but run takes Other"):
        _ = Engine(Wrong())


def test_engine_rejects_parameters_that_are_not_params() -> None:
    class Wrong(Model):
        task = "predict"

        @override
        async def run(self, item: str, params: dict[str, float]) -> str:
            return item

    with pytest.raises(TypeError, match=r"use a subclass of anybatch\.Params"):
        _ = Engine(Wrong())


def test_signature_may_be_wider_than_the_brackets() -> None:
    class Wide(Model[list[int], Threshold]):
        task = "predict"

        @override
        async def run(self, item: Sequence[float] | None, params: Params) -> object:
            return item

    assert Engine(Wide()).model.input_type == list[int]


def test_object_in_brackets_leaves_the_input_unchecked() -> None:
    class Unchecked(Model[object, Threshold]):
        task = "predict"

        @batched()
        def forward(self, batch: list[str]) -> list[str]:
            return batch

    assert Engine(Unchecked()).model.input_type is object


def test_quoted_names_resolve_and_unknown_ones_leave_the_input_unchecked() -> None:
    class Quoted(Model):
        task = "predict"

        @override
        async def run(self, item: "Later", params: "Threshold") -> "Missing":  # noqa: F821  # pyright: ignore
            return item

    class Unknown(Model):
        task = "predict"

        @override
        async def run(self, item: "Missing", params: Threshold) -> object:  # noqa: F821  # pyright: ignore
            return item

    assert (Quoted.input_type, Quoted.params_type) == (Later, Threshold)
    assert (Unknown.input_type, Unknown.params_type) == (object, Threshold)
    with capture_logs() as logs:
        _ = Engine(Unknown())
    assert [entry["event"] for entry in logs] == ["annotation_unresolved"]
    assert "Missing" in logs[0]["reason"]


class Later(BaseModel):
    text: str


def test_tokens_are_counted_only_inside_a_request() -> None:
    class Plain(Model[str]):
        pass

    with pytest.raises(RuntimeError, match="only in run"):
        Plain().count_tokens(1)
