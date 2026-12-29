"""Faster networks of the speech preset, compared with the loops of onnx-asr."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, override

import numpy as np
import numpy.typing as npt
import onnx
import pytest
from onnx import TensorProto, helper
from onnx_asr.models.gigaam import GigaamV2Rnnt
from onnx_asr.models.silero import SileroVad
from onnx_asr.vad import AudioChunk, AudioStream, ProbabilityChunk, Vad, iter_vad_frames, segment_chunks

from anybatch.presets.audio import SAMPLE_RATE
from anybatch.presets.speech_networks import WholeSilero, can_decode_together, decode_together

BLANK = 5


class FakeDecoder:
    """Remembers all tokens so far in its state."""

    def get_inputs(self) -> list[SimpleNamespace]:
        shapes = {"x": ["batch", 1], "h.1": [1, "batch", 320], "c.1": [1, "batch", 320]}
        return [SimpleNamespace(name=name, shape=shape) for name, shape in shapes.items()]

    def run(self, _: list[str], feeds: dict[str, Any]) -> list[npt.NDArray[np.float32]]:
        state = (
            np.asarray(feeds["h.1"], dtype=np.float32) * np.float32(0.5)
            + np.asarray(feeds["x"], dtype=np.float32)[None]
            + 1
        )
        return [state.transpose(1, 0, 2), state, np.asarray(feeds["c.1"], dtype=np.float32)]


class FakeJoiner:
    """Chooses a token by the sound and the state; about a half are blank."""

    def __init__(self, batch: int | str = "batch") -> None:
        self.batch = batch
        self.calls = 0

    def get_inputs(self) -> list[SimpleNamespace]:
        shapes = {"enc": [self.batch, 768, 1], "dec": [self.batch, 320, 1]}
        return [SimpleNamespace(name=name, shape=shape) for name, shape in shapes.items()]

    def run(self, _: list[str], feeds: dict[str, npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        self.calls += 1
        mixed = np.floor(feeds["enc"][:, 0, 0] * 100 + feeds["dec"][:, 0, 0] * 64).astype(np.int64)
        return [np.eye(BLANK + 1, dtype=np.float32)[np.minimum(mixed % 11, BLANK)][:, None, None]]


def rnnt(joiner: FakeJoiner) -> Any:
    model: Any = object.__new__(GigaamV2Rnnt)
    model.config, model.clamp_encoder_out_lens = {}, False
    model._decoder, model._joiner = FakeDecoder(), joiner
    model._blank_idx, model._vocab_size = BLANK, BLANK + 1
    return model


def test_batch_has_the_same_tokens_as_the_loop_of_the_library() -> None:
    lengths = np.array([40, 1, 0, 23, 37])
    encoded = np.random.default_rng(0).random((5, 40, 768), dtype=np.float32)
    joiner = FakeJoiner()
    model = rnnt(joiner)

    expected = [(list(ids), list(starts), list(ends)) for ids, starts, _, ends in model._decoding(encoded, lengths)]
    calls, joiner.calls = joiner.calls, 0
    found = [(ids, starts, ends) for ids, starts, _, ends in decode_together(model, encoded, lengths)]

    assert found == expected
    # The case covers several tokens at one step, up to the limit of three.
    assert max(starts.count(step) for _, starts, _ in found for step in starts) == 3
    assert joiner.calls < calls / 2


def test_networks_for_one_recording_are_left_to_the_library() -> None:
    assert can_decode_together(rnnt(FakeJoiner()))
    assert not can_decode_together(rnnt(FakeJoiner(batch=1)))
    assert not can_decode_together(SimpleNamespace())


@pytest.fixture(params=["renamed", "direct", "16k"])
def silero(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Build a network with the inputs of Silero VAD whose answer depends on the state and the context.

    Published versions end with nodes that rename the outputs, or with the choice of the sampling rate itself, or
    have no such choice.
    """

    def branch(name: str) -> onnx.GraphProto:
        louder = helper.make_tensor(f"{name}_gain", TensorProto.FLOAT, [], [2.0 if name == "a" else 3.0])
        nodes = [
            helper.make_node("ReduceMean", ["input"], [f"{name}_average"], keepdims=1, axes=[1]),
            helper.make_node("Mul", [f"{name}_average", f"{name}_gain"], [f"{name}_mean"]),
            helper.make_node("Add", ["state", f"{name}_mean"], [f"{name}_sum"]),
            helper.make_node("Tanh", [f"{name}_sum"], [f"{name}_state"]),
            helper.make_node("ReduceMean", [f"{name}_state"], [f"{name}_flat"], keepdims=0, axes=[0]),
            helper.make_node("ReduceMean", [f"{name}_flat"], [f"{name}_output"], keepdims=1, axes=[1]),
        ]
        outputs = [helper.make_tensor_value_info(f"{name}_{x}", TensorProto.FLOAT, None) for x in ("output", "state")]
        return helper.make_graph(nodes, name, [], outputs, [louder])

    rate = helper.make_tensor("rate", TensorProto.INT64, [], [SAMPLE_RATE])
    names = ["o", "s"] if request.param == "renamed" else ["output", "stateN"]
    network = branch("a")
    nodes = [
        helper.make_node("Equal", ["sr", "rate"], ["is_16k"]),
        helper.make_node("If", ["is_16k"], names, then_branch=network, else_branch=branch("b")),
    ]
    weights = [rate]
    if request.param == "renamed":
        nodes += [helper.make_node("Identity", ["o"], ["output"]), helper.make_node("Identity", ["s"], ["stateN"])]
    if request.param == "16k":
        ends = [
            helper.make_node("Identity", [f"a_{inner}"], [name])
            for inner, name in zip(("output", "state"), names, strict=True)
        ]
        nodes = [*network.node, *ends]
        weights += network.initializer
    graph = helper.make_graph(
        nodes,
        "silero",
        [
            helper.make_tensor_value_info("input", TensorProto.FLOAT, [None, None]),
            helper.make_tensor_value_info("state", TensorProto.FLOAT, [2, None, 128]),
            helper.make_tensor_value_info("sr", TensorProto.INT64, []),
        ],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, None) for name in ("output", "stateN")],
        weights,
    )
    path = tmp_path / "silero_vad.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8), path)
    return path


def probabilities(vad: Vad, samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    stream = AudioStream([AudioChunk(samples[None], np.array([len(samples)]))], batch_size=1)
    chunks = list(iter_vad_frames(vad, stream, SAMPLE_RATE))
    assert [end for chunk in chunks for end in chunk.end_samples if end >= 0] == [len(samples)]
    return np.concatenate([chunk.probabilities[0, : chunk.valid_frames[0]] for chunk in chunks])


@pytest.mark.parametrize("length", [0, 100, 512, 513, 2000 * 512, 2000 * 512 + 1])
def test_one_call_gives_the_same_as_a_call_for_each_step(silero: Path, length: int) -> None:
    samples = np.random.default_rng(0).normal(0, 0.3, length).astype(np.float32)
    options: Any = {"providers": ["CPUExecutionProvider"]}
    library = SileroVad({"model": silero}, lambda _: pytest.fail("not needed"), options)

    np.testing.assert_allclose(probabilities(WholeSilero(silero), samples), probabilities(library, samples), atol=1e-6)


def test_another_network_is_refused(tmp_path: Path) -> None:
    value = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Identity", ["x"], ["y"])], "g", [value], [value])
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8), tmp_path / "other.onnx"
    )

    with pytest.raises(ValueError, match="Silero"):
        _ = WholeSilero(tmp_path / "other.onnx")


def test_speech_without_a_pause_is_still_cut() -> None:
    class AlwaysSpeech(Vad):
        @override
        def iter_probabilities(self, stream: AudioStream, sample_rate: int) -> Any:
            steps = sum(1 for _ in stream.windows(512, 512))
            yield ProbabilityChunk(0, 512, np.ones((1, steps), np.float32))

    length = 60 * SAMPLE_RATE
    stream = AudioStream([AudioChunk(np.ones((1, length), np.float32), np.array([length]))], batch_size=1)
    frames = iter_vad_frames(AlwaysSpeech(), stream, SAMPLE_RATE)
    spans = list(segment_chunks(frames, SAMPLE_RATE, batch_size=1, max_speech_duration_s=7))

    assert max(span.end_sample - span.start_sample for span in spans) <= 7 * SAMPLE_RATE
    assert sum(span.end_sample - span.start_sample for span in spans) == length
