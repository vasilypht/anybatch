"""What a person types or names on the command line, as inputs of the model.

What a line means depends on the model::

    takes files (images)   paths, folders, patterns: photo.jpg "my scans/*.png"
    takes text             the line itself
    takes anything else    JSON; the brackets around a row may be left out
"""

import glob
import json
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, get_args, get_origin

from anybatch.annotations import resolve_alias
from anybatch.errors import InvalidInputError
from anybatch.inputs import ImageDecoder, InputParser

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"})
_TEXT_SUFFIXES = frozenset({".txt", ".json", ".jsonl"})


@dataclass(frozen=True, slots=True)
class Item:
    """One input of the model.

    Attributes
    ----------
    value : object
        The input, unless the model takes files.
    path : Path | None
        File the input comes from; ``None`` if it was typed.
    is_file : bool
        Whether the content of `path` is the input. It is read only when its
        turn comes, so a folder with thousands of photos does not fill the
        memory.
    """

    value: object = None
    path: Path | None = None
    is_file: bool = False

    def read(self) -> object:
        """Give the input as the engine takes it.

        Returns
        -------
        object
            Bytes of the file, or the value.
        """
        return self.path.read_bytes() if self.is_file and self.path is not None else self.value


class InputReader:
    """Reads inputs for one model.

    Parameters
    ----------
    parser : InputParser
        Parser of the engine.
    input_type : object
        ``Model.input_type``.

    Attributes
    ----------
    takes_files : bool
        Whether an input is the content of a file, such as an image.
    image_decoder : ImageDecoder | None
        Decodes such a file at its full size, if it is an image.
    takes_text : bool
        Whether an input is a string.
    """

    def __init__(self, parser: InputParser, input_type: object) -> None:
        resolved = resolve_alias(input_type)
        marks = get_args(resolved)[1:] if get_origin(resolved) is Annotated else ()
        self._parser: InputParser = parser
        self.takes_files: bool = parser.is_heavy
        self.image_decoder: ImageDecoder | None = next((mark for mark in marks if isinstance(mark, ImageDecoder)), None)
        self.takes_text: bool = not parser.is_heavy and parser.format.json_schema.get("type") == "string"

    @property
    def takes_images(self) -> bool:
        """Whether an input is the content of an image file."""
        return self.image_decoder is not None

    @property
    def description(self) -> str:
        """What to type, for people."""
        if self.takes_images:
            return "images"
        if self.takes_files:
            return "files"
        return "text" if self.takes_text else "JSON"

    def read_line(self, line: str) -> list[Item]:
        """Read what was typed.

        Parameters
        ----------
        line : str
            One line, or the value of ``--input``.

        Returns
        -------
        list[Item]
            At least one input.
        """
        if self.takes_files:
            return self.read_paths(split_paths(line))
        return [Item(value) for value in self._split(line if self.takes_text else self._parse_json(line))]

    def read_paths(self, names: Sequence[str]) -> list[Item]:
        """Read files, or note them for later if they are inputs themselves.

        For a model that does not take files, a ``.jsonl`` file has one input
        per line, and a ``.json`` file holds what goes into ``input`` of a
        request, one input or a list of them. Any other file is one text.

        Parameters
        ----------
        names : Sequence[str]
            Files, folders, and patterns such as ``scans/*.png``. Of a folder,
            the files directly in it are taken, by name.

        Returns
        -------
        list[Item]
            At least one input.
        """
        paths = [path for name in names for path in self._expand(name)]
        if self.takes_files:
            return [Item(path=path, is_file=True) for path in paths]
        items = [Item(value, path) for path in paths for value in self._read_file(path)]
        if not items:
            raise InvalidInputError("There is no input in these files.")
        return items

    def _expand(self, name: str) -> list[Path]:
        """Find the files that a name stands for.

        Parameters
        ----------
        name : str
            File, folder, or pattern.

        Returns
        -------
        list[Path]
            Existing files; at least one.

        Raises
        ------
        InvalidInputError
            If there are none.
        """
        path = Path(name).expanduser()
        if path.is_file():
            return [path]
        if path.is_dir():
            found = [child for child in sorted(path.iterdir()) if child.is_file() and self._fits(child)]
            if not found:
                raise InvalidInputError(f"There are no {self._file_kind} in the folder {name}.")
            return found
        found = [Path(match) for match in sorted(glob.glob(str(path), recursive=True)) if Path(match).is_file()]
        if not found:
            raise InvalidInputError(f"There is no file {name}.")
        return found

    @property
    def _file_kind(self) -> str:
        """Which files of a folder are taken, for an error message."""
        if self.takes_images:
            return "images"
        return "files" if self.takes_files else ".txt, .json, or .jsonl files"

    def _fits(self, path: Path) -> bool:
        """Tell whether to take a file of a folder.

        Parameters
        ----------
        path : Path
            File that was not named itself.

        Returns
        -------
        bool
            Whether it looks like an input; folders often hold other files too.
        """
        if self.takes_images:
            return path.suffix.lower() in IMAGE_SUFFIXES
        if self.takes_files:
            return not path.name.startswith(".")
        return path.suffix.lower() in _TEXT_SUFFIXES

    def _read_file(self, path: Path) -> list[object]:
        """Read a file for a model that takes values.

        Parameters
        ----------
        path : Path
            Existing file.

        Returns
        -------
        list[object]
            Inputs in the file.

        Raises
        ------
        InvalidInputError
            If it is not JSON or not text in UTF-8.
        """
        try:
            # -sig: editors on Windows may put a byte order mark first.
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidInputError(f"{path} is not a text file in UTF-8.") from exc
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            # Not splitlines(): it also breaks at characters that JSON allows
            # inside a string, such as U+2028.
            lines = enumerate(text.split("\n"), start=1)
            return [self._unwrap(_load_json(line, f"{path}, line {number}")) for number, line in lines if line.strip()]
        if suffix == ".json":
            return self._split(_load_json(text, str(path)))
        text = text.rstrip("\r\n")
        return self._split(text if self.takes_text else self._parse_json(text))

    def _unwrap(self, value: object) -> object:
        """Take the input out of a line of a ``.jsonl`` file.

        Parameters
        ----------
        value : object
            The input itself, or an object with it under ``input``. For
            texts, ``text`` is understood too, and other keys are ignored:
            datasets have them.

        Returns
        -------
        object
            The input.
        """
        if isinstance(value, dict):
            if self.takes_text:
                return value.get("input", value.get("text", value))
            # A row of a table may have a column named input, among others.
            if value.keys() == {"input"}:
                return value["input"]
        return value

    def _parse_json(self, text: str) -> object:
        """Read a value that is not text.

        Parameters
        ----------
        text : str
            JSON, or a row without brackets: ``5.1, 3.5, 1.4, 0.2``.

        Returns
        -------
        object
            The value; the text itself if it is neither, for the model to judge.
        """
        candidates = [text, f"[{text}]"] if self._parser.format.list_depth == 1 else [text]
        for candidate in candidates:
            try:
                return json.loads(candidate)
            except ValueError:
                continue
        return text

    def _split(self, value: object) -> list[object]:
        """Separate a value into inputs, as in the ``input`` field of a request.

        Parameters
        ----------
        value : object
            One input or a list of them.

        Returns
        -------
        list[object]
            The inputs.
        """
        return self._parser.format.split(value)


def _load_json(text: str, place: str) -> object:
    """Parse JSON from a file.

    Parameters
    ----------
    text : str
        JSON.
    place : str
        Where it was read, for the error message.

    Returns
    -------
    object
        The value.

    Raises
    ------
    InvalidInputError
        If it is malformed.
    """
    try:
        return json.loads(text)
    except ValueError as exc:
        raise InvalidInputError(f"{place}: not valid JSON: {exc}") from exc


def split_paths(line: str) -> list[str]:
    """Separate the paths in a line.

    Terminals quote or escape a file that is dropped on them, and people type
    names with spaces as they are, so a line that is a path is one path.

    Parameters
    ----------
    line : str
        What was typed.

    Returns
    -------
    list[str]
        Paths without quotes.

    Raises
    ------
    InvalidInputError
        If there is nothing in the line.

    Examples
    --------
    >>> split_paths("a.jpg 'my photo.jpg'")
    ['a.jpg', 'my photo.jpg']
    """
    line = line.strip()
    if not line:
        raise InvalidInputError("Name a file.")
    if Path(line).expanduser().exists():
        return [line]
    # In a path of Windows, a backslash is not an escape.
    is_posix = os.name != "nt"
    try:
        words = shlex.split(line, posix=is_posix)
    except ValueError:
        # An apostrophe in the name, not a quote.
        return [line]
    return words if is_posix else [word.strip("\"'") for word in words]
