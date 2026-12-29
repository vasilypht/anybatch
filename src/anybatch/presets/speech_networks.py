"""Faster ways to run two networks of the speech preset, with the same results.

``onnx-asr`` calls both of them from Python for every few milliseconds of sound,
and those calls limited a server with a GPU:

* Silero VAD ran once per 32 ms. Threads of the server fought over the
  interpreter: on 4 cores, 16 of them were slower than 2. :class:`WholeSilero`
  puts the loop into the ONNX graph and makes one call.
* The decoder of an RNN-T model read the recordings of a batch one by one.
  :func:`decode_together` reads them all at once.
"""

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast, override

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnx_asr.vad import AudioStream, ProbabilityChunk, Vad

from anybatch.presets.audio import SAMPLE_RATE

# What Silero VAD takes at 16 kHz: a step, and the end of the step before it.
_STEP = 512
_CONTEXT = 64
_STATE = (2, 1, 128)
# About a minute of sound. A call cannot be stopped, so an hour is not one call.
_STEPS_PER_CALL = 2000
# Steps of the encoder that the joiner looks at together. Most of them are blank.
_LOOKAHEAD = 4

type _Floats = npt.NDArray[np.float32]


class WholeSilero(Vad):
    """Silero VAD that reads a recording in one call, for one recording at a time.

    Every thread gets a session of its own: threads that share one wait for each
    other inside ONNX Runtime.

    Parameters
    ----------
    path : Path
        The file ``silero_vad.onnx``.

    Raises
    ------
    ValueError
        If the network in the file is not built as expected.
    """

    supported_sample_rates = (SAMPLE_RATE,)

    def __init__(self, path: Path) -> None:
        self._model: bytes = _put_loop_inside(onnx.load(path)).SerializeToString()
        self._local: threading.local = threading.local()
        try:
            _ = self._run(np.zeros((1, 1, _STEP), np.float32), np.zeros(_STATE, np.float32), _silence())
        except Exception as exc:
            # ONNX Runtime raises a separate, unrelated class for every status.
            raise ValueError(f"Cannot run {path} as one graph: {exc}") from exc

    @override
    def iter_probabilities(
        self, stream: AudioStream, sample_rate: Literal[8_000, 16_000]
    ) -> Iterator[ProbabilityChunk]:
        """Compute how likely each step is speech.

        Parameters
        ----------
        stream : AudioStream
            One recording.
        sample_rate : Literal[8_000, 16_000]
            Its rate; only 16 kHz is supported.

        Yields
        ------
        ProbabilityChunk
            Probabilities of up to a minute of steps.
        """
        # Not stream.windows(): it cuts the steps in Python, and threads would wait for each other again.
        pieces = [chunk.waveforms[0, : chunk.lengths[0]] for chunk in stream]
        samples = pieces[0] if len(pieces) == 1 else np.concatenate([_silence()[0, :0], *pieces])
        state, context = np.zeros(_STATE, np.float32), _silence()
        size = _STEPS_PER_CALL * _STEP
        for first in range(0, len(samples), size):
            piece = samples[first : first + size]
            if missing := -len(piece) % _STEP:
                piece = np.pad(piece, (0, missing))
            found, state, context = self._run(piece.reshape(-1, 1, _STEP), state, context)
            yield ProbabilityChunk(first, _STEP, found)

    def _run(self, steps: _Floats, state: _Floats, context: _Floats) -> tuple[_Floats, _Floats, _Floats]:
        """Run the network over consecutive steps.

        Parameters
        ----------
        steps : _Floats
            Samples, of the shape ``[steps, 1, 512]``.
        state : _Floats
            Memory of the network.
        context : _Floats
            Last samples before the first step.

        Returns
        -------
        tuple[_Floats, _Floats, _Floats]
            Probabilities ``[1, steps]``, and `state` and `context` to go on with.
        """
        session: ort.InferenceSession | None = getattr(self._local, "session", None)
        if session is None:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            options.enable_cpu_mem_arena = False
            options.log_severity_level = 3
            session = ort.InferenceSession(self._model, options, providers=["CPUExecutionProvider"])
            self._local.session = session
        feeds = {"steps": steps, "first_state": state, "first_context": context}
        found, state, context = cast(list[_Floats], session.run(["found", "last_state", "last_context"], feeds))
        return found.reshape(1, -1), state, context


def _silence() -> _Floats:
    """Make the context of the first step.

    Returns
    -------
    _Floats
        Zeros of the shape ``[1, 64]``.
    """
    return np.zeros((1, _CONTEXT), np.float32)


def _put_loop_inside(model: onnx.ModelProto) -> onnx.ModelProto:
    """Wrap Silero VAD into a graph that runs it over all steps.

    Parameters
    ----------
    model : onnx.ModelProto
        The published network: an ``If`` over the sampling rate, with a network
        for 16 kHz in one branch.

    Returns
    -------
    onnx.ModelProto
        A ``Scan`` over that branch.

    Raises
    ------
    ValueError
        If the network is built otherwise.
    """
    graph = model.graph
    choices = [node for node in graph.node if node.op_type == "If"]
    names = ({node.name for node in graph.input}, {node.name for node in graph.output})
    if len(choices) != 1 or names != ({"input", "state", "sr"}, {"output", "stateN"}):
        raise ValueError("Unexpected graph of Silero VAD.")
    (choice,) = choices
    network = next(attribute.g for attribute in choice.attribute if attribute.name == "then_branch")
    inner = {outer: value.name for outer, value in zip(choice.output, network.output, strict=True)}

    def tensor(name: str, *shape: int) -> onnx.ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    body = helper.make_graph(
        [
            helper.make_node("Concat", ["context", "step"], ["input"], axis=1),
            helper.make_node("Slice", ["step", "context_start", "context_end", "context_axis"], ["next_context"]),
            *network.node,
            *(
                helper.make_node("Identity", [inner.get(node.input[0], node.input[0])], list(node.output))
                for node in graph.node
                if node.op_type == "Identity"
            ),
        ],
        "step",
        [tensor("state", *_STATE), tensor("context", 1, _CONTEXT), tensor("step", 1, _STEP)],
        [tensor("stateN", *_STATE), tensor("next_context", 1, _CONTEXT), tensor("output", 1, 1)],
    )
    numbers = {
        "sr": np.array(SAMPLE_RATE, np.int64),
        "context_start": np.array([_STEP - _CONTEXT], np.int64),
        "context_end": np.array([_STEP], np.int64),
        "context_axis": np.array([1], np.int64),
    }
    steps = helper.make_tensor_value_info("steps", TensorProto.FLOAT, [None, 1, _STEP])
    found = helper.make_tensor_value_info("found", TensorProto.FLOAT, [None, 1, 1])
    whole = helper.make_graph(
        [
            helper.make_node(
                "Scan",
                ["first_state", "first_context", "steps"],
                ["last_state", "last_context", "found"],
                body=body,
                num_scan_inputs=1,
            )
        ],
        "recording",
        [tensor("first_state", *_STATE), tensor("first_context", 1, _CONTEXT), steps],
        [found, tensor("last_state", *_STATE), tensor("last_context", 1, _CONTEXT)],
        [
            *graph.initializer,
            *network.initializer,
            *(numpy_helper.from_array(value, name) for name, value in numbers.items()),
        ],
    )
    return helper.make_model(whole, opset_imports=model.opset_import, ir_version=model.ir_version)


def can_decode_together(asr: object) -> bool:
    """Tell whether :func:`decode_together` knows a model.

    Parameters
    ----------
    asr : object
        Model of onnx-asr.

    Returns
    -------
    bool
        Whether it is an RNN-T model with the expected networks, exported for
        any number of recordings.
    """
    known = ("_decoder", "_joiner", "_blank_idx", "_max_tokens_per_step", "PRED_HIDDEN", "_decoding")
    if not all(hasattr(asr, name) for name in known):
        return False
    model = cast(Any, asr)
    inputs = [*model._decoder.get_inputs(), *model._joiner.get_inputs()]
    axes = {"x": 0, "h.1": 1, "c.1": 1, "enc": 0, "dec": 0}
    return {node.name for node in inputs} == axes.keys() and not any(
        isinstance(node.shape[axes[node.name]], int) for node in inputs
    )


def decode_together(
    asr: Any,  # noqa: ANN401 - the names it uses are private in onnx-asr; can_decode_together() checks them.
    encoded: _Floats,
    lengths: npt.NDArray[np.int64],
    /,
    **_options: object,
) -> Iterator[tuple[list[int], list[int], None, list[int]]]:
    """Find the tokens of all recordings of a batch.

    Does the same as the ``_decoding`` of onnx-asr for each recording: at every
    step it takes the likeliest token until that is a blank.

    Parameters
    ----------
    asr : Any
        RNN-T model of onnx-asr.
    encoded : _Floats
        Output of the encoder, ``[recordings, steps, features]``.
    lengths : npt.NDArray[np.int64]
        Steps of each recording.
    **_options : object
        Options of onnx-asr that change nothing here.

    Yields
    ------
    tuple[list[int], list[int], None, list[int]]
        Tokens of a recording, the steps where they start, no probabilities,
        and the steps where they end.
    """
    count = len(encoded)
    if asr.clamp_encoder_out_lens:
        lengths = np.minimum(lengths, encoded.shape[1])
    blank, most = asr._blank_idx, asr._max_tokens_per_step

    def predict(last: npt.NDArray[np.int64], h: _Floats, c: _Floats) -> tuple[_Floats, _Floats, _Floats]:
        output, h, c = asr._decoder.run(["dec", "h", "c"], {"x": last[:, None], "h.1": h, "c.1": c})
        return output.transpose(0, 2, 1), h, c

    zeros = np.zeros((1, count, asr.PRED_HIDDEN), np.float32)
    predicted, h, c = predict(np.full(count, blank, np.int64), zeros, zeros)
    # ONNX Runtime may own these arrays, and the loop below changes them.
    predicted, h, c = predicted.copy(), h.copy(), c.copy()
    tokens: list[list[int]] = [[] for _ in range(count)]
    starts: list[list[int]] = [[] for _ in range(count)]
    step = np.zeros(count, np.int64)
    emitted = np.zeros(count, np.int64)  # Tokens found at the current step.
    while (rows := np.flatnonzero(step < lengths)).size:
        # A blank changes nothing for the next step, so several can be read ahead.
        ahead = step[rows, None] + np.arange(_LOOKAHEAD)
        inside = ahead < lengths[rows, None]
        sound = encoded[rows[:, None], np.minimum(ahead, encoded.shape[1] - 1)].reshape(-1, encoded.shape[2], 1)
        (scores,) = asr._joiner.run(["joint"], {"enc": sound, "dec": np.repeat(predicted[rows], _LOOKAHEAD, axis=0)})
        best = scores.reshape(len(sound), -1).argmax(axis=1).reshape(ahead.shape)
        is_token = (best != blank) & inside
        has_token = is_token.any(axis=1)
        skipped = np.where(has_token, is_token.argmax(axis=1), _LOOKAHEAD)
        step[rows] += skipped
        emitted[rows[skipped > 0]] = 0
        found = rows[has_token]
        if not found.size:
            continue
        chosen = best[has_token, skipped[has_token]]
        for row, token in zip(found.tolist(), chosen.tolist(), strict=True):
            tokens[row].append(token)
            starts[row].append(int(step[row]))
        predicted[found], h[:, found], c[:, found] = predict(chosen, h[:, found], c[:, found])
        emitted[found] += 1
        full = found[emitted[found] == most]
        step[full] += 1
        emitted[full] = 0
    for row in range(count):
        yield tokens[row], starts[row], None, [start + 1 for start in starts[row]]
