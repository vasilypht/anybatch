"""``anybatch run``: reading inputs, the console, and saved results."""

import asyncio
import io
import json
from collections.abc import Generator
from pathlib import Path
from typing import override

import numpy as np
import pytest
from PIL import Image as PilImage
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

import anybatch as ab
from anybatch.cli import app
from anybatch.console.files import ResultWriter, draw_regions
from anybatch.console.inputs import InputReader, split_paths
from anybatch.console.screen import Screen
from anybatch.console.session import Result, Session
from anybatch.console.shell import Shell, ShellCompleter
from anybatch.errors import InvalidInputError
from anybatch.inputs import build_parser

EXAMPLE = str(Path(__file__).parents[2] / "examples" / "two_stages.py")


class FindParams(ab.Params):
    conf: float = 0.25
    classes: list[int] | None = None


class Finder(ab.Model):
    """Finds one box as large as the image, unless ``conf`` is above 0.9."""

    task = "detect"

    @override
    async def run(self, item: ab.Image, params: FindParams) -> dict[str, object]:
        height, width = item.shape[:2]
        found = [{"label": "thing", "label_id": 0, "score": 0.9, "box": [0, 0, width, height]}]
        return {"width": width, "height": height, "detections": found if params.conf <= 0.9 else []}


class Upper(ab.Model):
    task = "ocr"

    @override
    async def run(self, item: str, params: ab.Params) -> dict[str, object]:
        if item == "broken":
            raise RuntimeError("no such luck")
        return {"text": item.upper()}


class Terminal:
    """A console whose output goes to a string."""

    def __init__(self, model: ab.Model, runner: asyncio.Runner) -> None:
        self._file: io.StringIO = io.StringIO()
        self.session: Session = Session(ab.Engine(model), "toy")
        runner.run(self.session.engine.start())
        self.screen: Screen = Screen(Console(file=self._file, width=200))
        self.screen.status = self.screen.output
        self.shell: Shell = Shell(self.session, self.screen, runner)
        self.runner: asyncio.Runner = runner

    def type(self, *lines: str) -> str:
        """Run lines and return what they printed."""
        start = self._file.tell()
        for line in lines:
            self.shell.handle(line)
        return self._file.getvalue()[start:]


@pytest.fixture
def runner() -> Generator[asyncio.Runner, None, None]:
    with asyncio.Runner() as runner:
        yield runner


@pytest.fixture
def finder(runner: asyncio.Runner) -> Generator[Terminal, None, None]:
    terminal = Terminal(Finder(), runner)
    yield terminal
    runner.run(terminal.session.engine.stop())


@pytest.fixture
def upper(runner: asyncio.Runner) -> Generator[Terminal, None, None]:
    terminal = Terminal(Upper(), runner)
    yield terminal
    runner.run(terminal.session.engine.stop())


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    folder = tmp_path / "my photos"
    folder.mkdir()
    for name in ("a.jpg", "b.png"):
        PilImage.new("RGB", (64, 48), "white").save(folder / name)
    _ = (folder / "notes.md").write_text("not a photo")
    return folder


# --- inputs


def reader(input_type: object) -> InputReader:
    return InputReader(build_parser(input_type), input_type)


@pytest.mark.parametrize(
    ("input_type", "line", "values"),
    [
        (str, '[1, "2"]', ['[1, "2"]']),
        (list[float], "[1, 2]", [[1, 2]]),
        (list[float], "1, 2.5", [[1, 2.5]]),
        (list[float], "[[1, 2], [3, 4]]", [[1, 2], [3, 4]]),
        (dict[str, float], '{"a": 1}', [{"a": 1}]),
        (float, "7", [7]),
        (list[float], "one, two", ["one, two"]),
    ],
    ids=["text stays text", "row", "row without brackets", "two rows", "object", "number", "not JSON"],
)
def test_line_is_read_as_the_model_takes_it(input_type: object, line: str, values: list[object]) -> None:
    assert [item.value for item in reader(input_type).read_line(line)] == values


def test_paths_may_have_spaces_quotes_and_patterns(photos: Path) -> None:
    images = reader(ab.Image)
    expected = [photos / "a.jpg", photos / "b.png"]
    assert [item.path for item in images.read_line(str(photos))] == expected
    assert [item.path for item in images.read_line(f"'{photos}/a.jpg' '{photos}/b.png'")] == expected
    assert [item.path for item in images.read_line(f"'{photos}/*.png'")] == expected[1:]
    assert split_paths("it's.jpg") == ["it's.jpg"]


def test_missing_files_are_named(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError, match="no file nothing.jpg"):
        _ = reader(ab.Image).read_line("nothing.jpg")
    with pytest.raises(InvalidInputError, match="no images in the folder"):
        _ = reader(ab.Image).read_line(str(tmp_path))


@pytest.mark.parametrize(
    ("name", "content", "values"),
    [
        ("a.txt", "one\ntwo\n", ["one\ntwo"]),
        ("a.json", '["one", "two"]', ["one", "two"]),
        ("a.jsonl", '"one\u2028"\n\n{"input": "two"}\n{"text": "three", "id": 3}\n', ["one\u2028", "two", "three"]),
    ],
)
def test_text_files(tmp_path: Path, name: str, content: str, values: list[str]) -> None:
    path = tmp_path / name
    _ = path.write_text(content, encoding="utf-8")
    items = reader(str).read_paths([str(path)])
    assert [item.value for item in items] == values
    assert {item.path for item in items} == {path}


def test_row_from_jsonl_keeps_its_columns(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    _ = path.write_text('{"input": 1, "b": 2}\n{"input": {"b": 3}}\n')
    items = reader(dict[str, float]).read_paths([str(path)])
    assert [item.value for item in items] == [{"input": 1, "b": 2}, {"b": 3}]


def test_malformed_jsonl_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    _ = path.write_text('"one"\n{oops\n')
    with pytest.raises(InvalidInputError, match="line 2: not valid JSON"):
        _ = reader(str).read_paths([str(path)])


# --- the console


def test_text_is_answered_and_file_command_reads_files(upper: Terminal, tmp_path: Path) -> None:
    _ = (tmp_path / "a.txt").write_text("from a file")
    assert "HELLO THERE" in upper.type("hello there")
    assert "FROM A FILE" in upper.type(f"/file {tmp_path / 'a.txt'}")
    assert "/HOME" in upper.type(" /home")


def test_parameters_are_checked_when_set_and_can_be_reset(finder: Terminal, photos: Path) -> None:
    photo = str(photos / "a.jpg")
    assert "thing" in finder.type(photo)
    assert "conf" in finder.type("/set conf=0.95 classes=0,5")
    assert finder.session.params == {"conf": "0.95", "classes": ["0", "5"]}
    assert "Nothing found." in finder.type(photo)
    assert "conf: Input should be a valid number" in finder.type("/set conf=high")
    assert "Parameters of the model: conf, classes" in finder.type("/set nope=1")
    assert finder.session.params["conf"] == "0.95"
    _ = finder.type("/set classes=[0, 5]", "/reset conf")
    assert finder.session.params == {"classes": [0, 5]}


def test_error_of_the_model_shows_its_stack_and_does_not_end_the_console(upper: Terminal) -> None:
    printed = upper.type("broken")
    assert "Traceback" in printed
    assert "Error: no such luck" in printed
    assert upper.shell.has_failed
    assert "FINE" in upper.type("fine")


def test_unknown_command_is_not_sent_to_the_model(upper: Terminal) -> None:
    assert "There is no command /sett" in upper.type("/sett x=1")
    assert "no result yet" in upper.type("/json")


def test_absolute_path_is_not_a_command(finder: Terminal, photos: Path) -> None:
    assert "thing" in finder.type(str(photos / "a.jpg"))
    assert "There is no command /parms" in finder.type("/parms")


def test_exit_ends_the_lines_of_a_pipe(upper: Terminal) -> None:
    upper.shell.run_lines(["/exit\n", "broken\n"])
    assert not upper.shell.has_failed


def test_completion_offers_commands_parameters_and_paths(finder: Terminal, photos: Path) -> None:
    completer = ShellCompleter(finder.shell.commands, finder.session)

    def complete(line: str) -> list[str]:
        return [found.text for found in completer.get_completions(Document(line), CompleteEvent())]

    assert "/params" in complete("/par")
    assert complete("/set conf=1 cl") == ["classes="]
    assert complete(f"{photos}/a") == [".jpg"]


# --- running and saving


def test_results_come_in_order_and_failures_stay_apart(upper: Terminal) -> None:
    results: list[Result] = []
    items = [item for n in range(300) for item in upper.session.reader.read_line("broken" if n == 7 else str(n))]
    summary = upper.runner.run(upper.session.run(items, results.append))
    assert (summary.count, summary.failed) == (300, 1)
    assert [result.index for result in results] == list(range(300))
    assert results[299].entry["text"] == "299"
    assert json.loads(results[7].to_json())["error"] == {"message": "no such luck"}


def test_jsonl_is_written_while_the_run_goes_on(upper: Terminal, tmp_path: Path) -> None:
    path = tmp_path / "new" / "result.jsonl"
    items = upper.session.reader.read_line("one") + upper.session.reader.read_line("two")
    with ResultWriter(upper.session, path, items) as writer:
        lines_after_each: list[int] = []

        def on_result(result: Result) -> None:
            writer.write(result)
            lines_after_each.append(len(path.read_text().splitlines()))

        _ = upper.runner.run(upper.session.run(items, on_result))
    assert lines_after_each == [1, 2]
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"index": 0, "object": "ocr", "text": "ONE"},
        {"index": 1, "object": "ocr", "text": "TWO"},
    ]


def test_save_draws_boxes_and_never_replaces_an_input(finder: Terminal, photos: Path, tmp_path: Path) -> None:
    source = photos / "b.png"
    before = source.read_bytes()
    target = tmp_path / "result.png"
    assert "Saved to" in finder.type(str(source), f"/save {target}")
    with PilImage.open(target) as picture:
        assert picture.size == (64, 48)
        assert picture.convert("RGB").getpixel((0, 40)) != (255, 255, 255)
    assert "overwrite the inputs" in finder.type(f"/save {source}")
    assert "overwrite the inputs" in finder.type(f"/save {photos}")
    assert source.read_bytes() == before


def test_folder_gets_a_picture_per_input_and_the_jsonl(finder: Terminal, photos: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    PilImage.new("RGB", (8, 8)).save(other / "a.jpg")
    folder = tmp_path / "out"
    printed = finder.type(f"'{photos}' '{other}'", f"/save {tmp_path / 'one.jpg'}", f"/save {folder}")
    assert "name a folder" in printed
    assert sorted(path.name for path in folder.iterdir()) == ["a-2.jpg", "a.jpg", "b.png", "results.jsonl"]
    lines = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    assert [line["file"] for line in lines] == [str(photos / "a.jpg"), str(photos / "b.png"), str(other / "a.jpg")]


def test_result_without_places_has_no_picture(upper: Terminal, tmp_path: Path) -> None:
    assert "nothing to draw" in upper.type("text", f"/save {tmp_path / 'a.png'}")
    assert "Cannot save as .doc" in upper.type(f"/save {tmp_path / 'a.doc'}")


@pytest.mark.parametrize(
    "mask",
    [
        {"format": "polygon", "points": [[[2, 1], [3, 1], [3, 3], [2, 3]]]},
        # By columns: two empty ones of 4 pixels and one more pixel, then the object.
        {"format": "rle", "size": [4, 6], "counts": [9, 3, 1, 3, 8]},
    ],
    ids=["polygon", "rle"],
)
def test_masks_are_painted_where_the_object_is(mask: dict[str, object]) -> None:
    size = (6, 4)
    entry = {"detections": [{"polygon": [[0, 0], [1, 0], [0, 0]], "mask": mask}]}
    pixels = np.asarray(draw_regions(PilImage.new("RGB", size, "white"), entry))
    is_painted = (pixels[1:] != 255).any(axis=2)
    assert is_painted[:, 2:4].all()
    assert not is_painted[:, 4:].any()


# --- the command


@pytest.fixture
def _own_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the command, which runs in this process, from changing the logs of other tests."""
    monkeypatch.setattr("anybatch.cli.configure_logging", lambda *_: None)


@pytest.mark.usefixtures("_own_logging")
def test_command_prints_json_lines_alone_on_stdout(tmp_path: Path) -> None:
    path = tmp_path / "texts.jsonl"
    _ = path.write_text('"milk/bread"\n"tea"\n')
    result = CliRunner().invoke(app, ["run", EXAMPLE, str(path), "--param", "min_length=4", "--json"])
    assert result.exit_code == 0, result.output
    assert [json.loads(line)["text"] for line in result.stdout.splitlines()] == ["MILK\nBREAD", ""]


@pytest.mark.usefixtures("_own_logging")
def test_command_answers_the_lines_of_a_pipe() -> None:
    result = CliRunner().invoke(app, ["run", EXAMPLE], input="tea\n/nope\n")
    assert result.stdout == "TEA\n"
    assert result.exit_code == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["missing.txt"], "no file missing.txt"),
        (["--input", "a", "-o", "result.doc"], "Cannot save as .doc"),
        (["--input", "a", "--param", "min_length=x"], "min_length: Input should be a valid integer"),
        (["--weights", "a.pt"], "Unknown option --weights"),
        (["--json"], "need files or --input"),
    ],
)
@pytest.mark.usefixtures("_own_logging")
def test_wrong_arguments_end_before_the_model_loads(arguments: list[str], message: str) -> None:
    result = CliRunner().invoke(app, ["run", EXAMPLE, *arguments])
    assert result.exit_code == 2
    assert message in result.stderr
