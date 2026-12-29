"""Choose a preset by what is inside a file or a folder with weights.

::

    folder ── config.json, modules.json ─────────> transformers, embeddings, rerank, timm
    file ──┬─ PyTorch ── names of the classes ───> yolo
           ├─ pickle ─── class of the object ────> sklearn
           ├─ .onnx ─────────────────────────────> onnx
           └─ anything else, or weights alone ───> UnknownModelError

The first bytes tell only the format, so the names of the classes stored in
the file decide. Nothing is unpickled: that would run code from the file before
the operator knows what it is. No model runtime is imported either, so a
missing one is reported by the preset, with the extra to install.
"""

import bz2
import gzip
import io
import json
import lzma
import pickletools
import zipfile
import zlib
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast

from anybatch.errors import AnyBatchError
from anybatch.presets import PRESET_BY_SUFFIX, PRESETS

# What torch.save writes first: a zip archive, or before PyTorch 1.6 a pickle
# of this number.
_ZIP_MAGIC = b"PK\x03\x04"
_OLD_TORCH_MAGIC = b"\x80\x02\x8a\x0al\xfc\x9cF\xf9 j\xa8P\x19."
# The old format is a sequence of pickles; the object is the fourth of them,
# after the magic number, the version, and the properties of the machine.
_OLD_TORCH_OBJECT = 3

# joblib.dump compresses with these.
_DECOMPRESSORS: Mapping[bytes, Callable[[Path], object]] = {
    b"\x1f\x8b": gzip.open,
    b"BZh": bz2.open,
    b"\xfd7zXZ": lzma.open,
    b"\x5d\x00\x00": lzma.open,
}
_ZLIB_MAGIC = b"\x78"
# Enough to reach the first class of a pickle.
_HEAD_BYTES = 65536

# Packages whose models have the interface of scikit-learn.
_SKLEARN_PACKAGES = {"sklearn", "xgboost", "lightgbm", "catboost", "imblearn"}
# Packages whose classes surround plain weights: tensors, dicts, settings.
_WEIGHTS_PACKAGES = {"torch", "collections", "numpy", "builtins", "__builtin__", "argparse", "pathlib", "copyreg"}
# How pickle rebuilds objects; says nothing about the object itself.
_PICKLE_HELPERS = {"copyreg", "copy_reg"}


class UnknownModelError(AnyBatchError):
    """It is not clear which preset serves a file or a folder."""


@dataclass(frozen=True, slots=True)
class Detected:
    """A preset that fits a file or a folder.

    Attributes
    ----------
    preset : str
        Name of the preset.
    weights : str
        Value of its option ``--weights``.
    reason : str
        What the choice is based on, for the operator to check.
    """

    preset: str
    weights: str
    reason: str


def detect_model(path: Path) -> Detected:
    """Choose the preset for a file or a folder.

    Parameters
    ----------
    path : Path
        Existing file or folder.

    Returns
    -------
    Detected
        The preset, and why it was chosen.

    Raises
    ------
    UnknownModelError
        If no preset is certain to fit. The message says what was found and
        how to name a preset.
    """  # noqa: DOC502  (raised by the helpers)
    return _detect_folder(path) if path.is_dir() else _detect_file(path)


def _detect_folder(path: Path) -> Detected:
    """Choose the preset for a folder saved by a library of Hugging Face.

    Parameters
    ----------
    path : Path
        The folder.

    Returns
    -------
    Detected
        The preset, and why it was chosen.

    Raises
    ------
    UnknownModelError
        If the configuration is missing or is for something else.
    """
    config = _read_object(path / "config.json")
    architectures = config.get("architectures")
    architecture = str(architectures[0]) if isinstance(architectures, list) and architectures else None
    if architecture and _is_reranker(path, config, architecture):
        return Detected("rerank", str(path), f"config.json names {architecture} with one score for a pair of texts")
    if architecture and architecture.endswith(("ForSequenceClassification", "ForTokenClassification")):
        # Before modules.json: classifiers of sentence-transformers have both.
        return Detected("transformers", str(path), f"config.json names {architecture}")
    if (path / "modules.json").is_file():
        kind = _read_object(path / "config_sentence_transformers.json").get("model_type", "SentenceTransformer")
        if (path / "config_setfit.json").is_file():
            # Served as embeddings, it would silently lose its classifier.
            kind = "SetFit"
        if kind == "CrossEncoder":
            # A language model; a classifier has been recognized above.
            return Detected("rerank", str(path), "config_sentence_transformers.json names a CrossEncoder")
        if kind != "SentenceTransformer":
            raise _unknown(path, f"is a {kind} model, which no preset serves")
        return Detected("embeddings", str(path), "modules.json is that of sentence-transformers")
    if isinstance(config.get("architecture"), str) and "pretrained_cfg" in config:
        return Detected("timm", f"local-dir:{path}", f"config.json names {config['architecture']} of timm")
    if architecture:
        raise _unknown(path, f"has a model {architecture}, which no preset is sure to fit")
    raise _unknown(path, "has no config.json or modules.json that names a model")


def _is_reranker(path: Path, config: Mapping[str, object], architecture: str) -> bool:
    """Tell a reranker from other models that score a whole text.

    Parameters
    ----------
    path : Path
        Folder of the model.
    config : Mapping[str, object]
        Its ``config.json``.
    architecture : str
        Class of the network.

    Returns
    -------
    bool
        Whether it gives one score and was not trained for regression with
        transformers, which notes that in the configuration. A model saved as
        a cross-encoder is taken at its word.
    """
    labels = config.get("id2label")
    if not architecture.endswith("ForSequenceClassification") or not isinstance(labels, dict) or len(labels) != 1:
        return False
    is_cross_encoder = (
        "sentence_transformers" in config
        or _read_object(path / "config_sentence_transformers.json").get("model_type") == "CrossEncoder"
    )
    return is_cross_encoder or config.get("problem_type") is None


def _detect_file(path: Path) -> Detected:
    """Choose the preset for a file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    Detected
        The preset, and why it was chosen.

    Raises
    ------
    UnknownModelError
        If the format is unknown, or the file does not say which model it is.
    """
    with path.open("rb") as file:
        head = file.read(16)
    if head.startswith((_ZIP_MAGIC, _OLD_TORCH_MAGIC)):
        return _detect_torch(path)
    if head[8:9] == b"{" and int.from_bytes(head[:8], "little") < path.stat().st_size:
        raise _weights_alone(path)  # safetensors: the length of a JSON header, then the header
    preset = PRESET_BY_SUFFIX.get(path.suffix)
    if preset == "onnx":
        # A protobuf has no signature. The preset itself finds YOLO inside.
        return Detected("onnx", str(path), "the suffix is .onnx")
    found = _pickled_class(path, head)
    if preset == "sklearn" or (found and found.partition(".")[0] in _SKLEARN_PACKAGES):
        # With the suffix any class will do: one's own may have `predict` too.
        return Detected("sklearn", str(path), f"the file holds {found}" if found else f"the suffix is {path.suffix}")
    raise _unknown(path, f"holds {found}" if found else "is in a format that is not recognized")


def _detect_torch(path: Path) -> Detected:
    """Tell a YOLO of ultralytics from other files of PyTorch.

    Parameters
    ----------
    path : Path
        File in one of the formats of ``torch.save``, or another zip archive.

    Returns
    -------
    Detected
        The preset ``yolo``.

    Raises
    ------
    UnknownModelError
        If the file is anything else, or a YOLO without the suffix ``.pt``.
    """
    try:
        classes = _torch_classes(path)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise _unknown(path, f"cannot be read: {exc}") from exc
    if classes is None:
        raise _unknown(path, "is an archive, but not one of torch.save")
    for name in classes:
        if name.startswith("ultralytics."):
            if path.suffix != ".pt":
                # With another suffix ultralytics takes the file for an exported
                # model and fails while loading it.
                raise UnknownModelError(
                    f"{path} holds {name}, but ultralytics reads weights only from .pt files; rename it to {path.stem}.pt."
                )
            return Detected("yolo", str(path), f"the file holds {name}")
    for name in classes:
        if name.startswith("torch.nn.modules.") or name.partition(".")[0] not in _WEIGHTS_PACKAGES:
            raise _unknown(path, f"holds {name}, not a YOLO of ultralytics")
    raise _weights_alone(path)


def _torch_classes(path: Path) -> list[str] | None:
    """List the classes and functions that a file of PyTorch refers to.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    list[str] | None
        Full names in the order of the file, or ``None`` for an archive that
        ``torch.save`` did not write, TorchScript included.

    Raises
    ------
    ValueError
        If the archive or the pickle is damaged.
    """
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            pickle = next((name for name in names if name.count("/") == 1 and name.endswith("/data.pkl")), None)
            if pickle is None or pickle.replace("data.pkl", "constants.pkl") in names:
                return None
            return list(_pickled_names(io.BytesIO(archive.read(pickle))))
    with path.open("rb") as file:
        if file.read(len(_ZIP_MAGIC)) == _ZIP_MAGIC:
            # Read as a pickle, it would fail over whatever its bytes happen to mean.
            raise ValueError("the end of the archive is missing, as after an interrupted download")
        _ = file.seek(0)
        for _ in range(_OLD_TORCH_OBJECT):
            for _ in pickletools.genops(file):
                pass
        return list(_pickled_names(file))


def _pickled_class(path: Path, head: bytes) -> str | None:
    """Find the class of the object in a pickle, such as a file of joblib.

    Parameters
    ----------
    path : Path
        The file, possibly compressed.
    head : bytes
        Its first bytes.

    Returns
    -------
    str | None
        Full name of the first class in it, which is that of the object
        itself unless the object is a list or a dict. ``None`` if there is no
        class or the file is not a pickle.
    """
    try:
        with _open_pickle(path, head) as file:
            return next((name for name in _pickled_names(file) if name.partition(".")[0] not in _PICKLE_HELPERS), None)
    except (OSError, EOFError, ValueError, zlib.error, lzma.LZMAError):
        return None


def _open_pickle(path: Path, head: bytes) -> IO[bytes]:
    """Open a file, undoing the compression of joblib.

    Parameters
    ----------
    path : Path
        The file.
    head : bytes
        Its first bytes.

    Returns
    -------
    IO[bytes]
        Decompressed contents; only their beginning for zlib, which has no
        file object in the standard library.
    """
    for magic, decompress in _DECOMPRESSORS.items():
        if head.startswith(magic):
            return cast(IO[bytes], decompress(path))
    if head.startswith(_ZLIB_MAGIC):
        with path.open("rb") as file:
            return io.BytesIO(zlib.decompressobj().decompress(file.read(_HEAD_BYTES)))
    return path.open("rb")


def _pickled_names(file: IO[bytes]) -> Iterator[str]:
    """Read the names of classes and functions from a pickle without loading it.

    Parameters
    ----------
    file : IO[bytes]
        Stream at the start of a pickle.

    Yields
    ------
    str
        Full name, such as ``"sklearn.pipeline.Pipeline"``, in the order of the
        file; may repeat.

    Raises
    ------
    ValueError
        If this is not a pickle, or the end is missing.
    """  # noqa: DOC502  (raised by pickletools)
    # Since protocol 4 a name is two strings taken from the stack, and a string
    # that was used before comes from the memo by its number.
    strings: list[str] = []
    memo: dict[int, object] = {}
    last: object = None
    for opcode, argument, _ in pickletools.genops(file):
        if opcode.name == "GLOBAL":
            yield cast(str, argument).replace(" ", ".")
        elif opcode.name == "STACK_GLOBAL" and len(strings) == 2:
            yield ".".join(strings)
        if opcode.name == "MEMOIZE":
            memo[len(memo)] = last
            continue
        if "PUT" in opcode.name:
            memo[cast(int, argument)] = last
            continue
        last = memo.get(cast(int, argument)) if opcode.name.endswith("GET") else argument
        if isinstance(last, str):
            strings = [*strings[-1:], last]


def _read_object(path: Path) -> dict[str, object]:
    """Read a JSON file with an object.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict[str, object]
        Its contents; empty if there is no such file or it holds something
        else.
    """
    try:
        value = cast(object, json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}
    return cast(dict[str, object], value) if isinstance(value, dict) else {}


def _weights_alone(path: Path) -> UnknownModelError:
    """Explain that a file has numbers but not the network they belong to.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    UnknownModelError
        Error to raise.
    """
    if (path.parent / "config.json").is_file():
        return UnknownModelError(f"{path} holds only weights; serve its folder: anybatch serve {path.parent}")
    return UnknownModelError(
        f"{path} holds only weights and does not say which network they are for. For an image classifier of timm: "
        + f"anybatch serve timm --weights ARCHITECTURE --checkpoint {path} --labels cat,dog. "
        + "For another network, write a model class: anybatch serve file.py:Class."
    )


def _unknown(path: Path, found: str) -> UnknownModelError:
    """Explain that the operator has to choose.

    Parameters
    ----------
    path : Path
        File or folder.
    found : str
        What it is, as the rest of a sentence that starts with the path.

    Returns
    -------
    UnknownModelError
        Error to raise.
    """
    return UnknownModelError(
        f"{path} {found}. If a preset fits, name it: anybatch serve PRESET --weights {path}, "
        + f"where PRESET is one of {', '.join(PRESETS)}. Otherwise write a model class: anybatch serve file.py:Class."
    )
