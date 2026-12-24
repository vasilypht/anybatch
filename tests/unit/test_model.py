"""What a model class may look like and which mistakes are caught early."""

from typing import override

import pytest

from anybatch import Engine, Model, Params, batched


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
