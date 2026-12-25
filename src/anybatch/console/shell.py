"""The prompt of ``anybatch run``: lines are inputs, ``/`` starts a command."""

import asyncio
import shlex
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import override

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import InMemoryHistory
from rich.table import Table
from rich.text import Text

from anybatch.console.files import ResultWriter
from anybatch.console.inputs import Item, split_paths
from anybatch.console.screen import Screen
from anybatch.console.session import Result, Session
from anybatch.console.view import describe_error, format_param, show_params
from anybatch.errors import AnyBatchError, InvalidInputError


@dataclass(frozen=True, slots=True)
class _Command:
    """A command of the console.

    Attributes
    ----------
    run : Callable[[str], None]
        Takes the rest of the line.
    usage : str
        Arguments, for the help.
    help : str
        What it does.
    """

    run: Callable[[str], None]
    usage: str
    help: str


class Shell:
    """Reads lines and answers them.

    Parameters
    ----------
    session : Session
        The model, started on the loop of `runner`.
    screen : Screen
        Where to print.
    runner : asyncio.Runner
        Runs the engine. Ctrl+C stops what it runs and not the console.

    Attributes
    ----------
    has_failed : bool
        Whether a line has failed so far; the exit code of a script.
    commands : Mapping[str, _Command]
        Commands by name, with the slash.
    """

    def __init__(self, session: Session, screen: Screen, runner: asyncio.Runner) -> None:
        self._session: Session = session
        self._screen: Screen = screen
        self._runner: asyncio.Runner = runner
        self._last: list[Result] = []
        self.has_failed: bool = False
        self.commands: Mapping[str, _Command] = {
            "/file": _Command(self._run_files, "PATH...", "run files, folders, or patterns such as *.txt"),
            "/set": _Command(self._set, "NAME=VALUE...", "change parameters of the model"),
            "/reset": _Command(self._reset, "[NAME...]", "return parameters to their defaults"),
            "/params": _Command(self._show_params, "", "show the parameters"),
            "/json": _Command(self._show_json, "", "show the last result in full, as JSON"),
            "/save": _Command(self._save, "PATH", "save the last result: .jsonl, .txt, .jpg with boxes, or a folder"),
            "/help": _Command(self._show_help, "", "show this help"),
            "/exit": _Command(self._exit, "", "leave; Ctrl+D does the same"),
        }

    def run_terminal(self) -> None:
        """Talk to a person until they leave."""
        self.greet()
        # In memory only: what people type may be private.
        prompt: PromptSession[str] = PromptSession(
            history=InMemoryHistory(),
            auto_suggest=AutoSuggestFromHistory(),
            completer=ShellCompleter(self.commands, self._session),
            complete_while_typing=True,
            bottom_toolbar=self._toolbar,
        )
        while True:
            try:
                self.handle(prompt.prompt("> "))
            except KeyboardInterrupt:
                # Ctrl+C clears the line, as in other consoles.
                continue
            except EOFError:
                return

    def run_lines(self, lines: Iterable[str]) -> None:
        """Answer the lines of a pipe.

        Parameters
        ----------
        lines : Iterable[str]
            Inputs and commands.
        """
        for line in lines:
            try:
                self.handle(line)
            except EOFError:
                return

    def greet(self) -> None:
        """Say which model this is and what to type."""
        session = self._session
        self._screen.output.print(
            Text.assemble((session.name, "bold cyan"), f" · {session.task} · takes {session.reader.description}")
        )
        hint = "Type a path, or drop a file here." if session.reader.takes_files else "Type an input, or /file PATH."
        self._screen.output.print(Text(f"{hint} /help shows the commands.", "dim"))

    def handle(self, line: str) -> None:
        """Run one line and print what comes out, errors included.

        Parameters
        ----------
        line : str
            An input or a command. A line that starts with a space is always
            an input.

        Raises
        ------
        EOFError
            If the line asks to leave.
        """
        line = line.rstrip("\r\n")
        if not line.strip():
            return
        name, _, rest = line.partition(" ")
        try:
            if name in self.commands:
                self.commands[name].run(rest.strip())
            elif line.startswith("/") and not self._is_path(line):
                raise InvalidInputError(f"There is no command {name}; see /help. For an input, start with a space.")
            else:
                self._run(self._session.reader.read_line(line.strip()))
        except (AnyBatchError, OSError, ValueError) as exc:
            self.has_failed = True
            self._screen.status.print(describe_error(exc), soft_wrap=True)
        except KeyboardInterrupt:
            self._screen.status.print(Text("Stopped.", "yellow"))

    def _is_path(self, line: str) -> bool:
        """Tell an absolute path from a mistyped command.

        Parameters
        ----------
        line : str
            Line that starts with a slash.

        Returns
        -------
        bool
            Whether the model takes files and the line looks like a path.
        """
        return self._session.reader.takes_files and ("/" in line[1:] or Path(line.strip()).exists())

    def _run(self, items: list[Item]) -> None:
        """Run inputs and remember the results for ``/json`` and ``/save``.

        Parameters
        ----------
        items : list[Item]
            The inputs.
        """
        self._last = []
        summary = self._runner.run(self._screen.run(self._session, items, keep=self._last))
        self.has_failed |= summary.failed > 0

    def _run_files(self, rest: str) -> None:
        """Handle ``/file``.

        Parameters
        ----------
        rest : str
            Paths.
        """
        self._run(self._session.reader.read_paths(split_paths(rest)))

    def _set(self, rest: str) -> None:
        """Handle ``/set``.

        Parameters
        ----------
        rest : str
            ``name=value`` pairs; quotes keep spaces together. Without any,
            the parameters are shown.
        """
        if rest:
            self._session.set(read_pairs(_split_words(rest)))
        self._show_params("")

    def _reset(self, rest: str) -> None:
        """Handle ``/reset``.

        Parameters
        ----------
        rest : str
            Names of parameters.
        """
        self._session.reset(rest.split())
        self._show_params("")

    def _show_params(self, rest: str) -> None:
        """Handle ``/params``.

        Parameters
        ----------
        rest : str
            Not used.
        """
        show_params(self._screen.output, self._session)

    def _show_json(self, rest: str) -> None:
        """Handle ``/json``.

        Parameters
        ----------
        rest : str
            Not used.
        """
        for result in self._results():
            self._screen.output.print_json(result.to_json(), ensure_ascii=False)

    def _save(self, rest: str) -> None:
        """Handle ``/save``.

        Parameters
        ----------
        rest : str
            One path.

        Raises
        ------
        InvalidInputError
            If there is no path.
        """
        if not rest:
            raise InvalidInputError("Name a file: /save result.jsonl.")
        results = self._results()
        # A name that exists is taken whole; quotes are removed from others.
        path = Path(" ".join(split_paths(rest)))
        with ResultWriter(self._session, path, [result.item for result in results]) as writer:
            for result in results:
                writer.write(result)
        self._screen.status.print(Text(f"Saved to {writer.path}", "green"), soft_wrap=True)

    def _results(self) -> list[Result]:
        """Give the last results.

        Returns
        -------
        list[Result]
            At least one.

        Raises
        ------
        InvalidInputError
            If nothing has run yet.
        """
        if not self._last:
            raise InvalidInputError("There is no result yet; run an input first.")
        return self._last

    def _show_help(self, rest: str) -> None:
        """Handle ``/help``.

        Parameters
        ----------
        rest : str
            Not used.
        """
        table = Table(box=None, show_header=False, pad_edge=False)
        takes_files = self._session.reader.takes_files
        what = "PATH..." if takes_files else self._session.reader.description
        table.add_row(Text(what, "cyan"), "run the model")
        for name, command in self.commands.items():
            table.add_row(Text(f"{name} {command.usage}", "cyan"), command.help)
        self._screen.output.print(table)

    def _exit(self, rest: str) -> None:
        """Handle ``/exit``.

        Parameters
        ----------
        rest : str
            Not used.

        Raises
        ------
        EOFError
            Always; it ends the console.
        """
        raise EOFError

    def _toolbar(self) -> FormattedText:
        """Show the model and the parameters that were changed.

        Returns
        -------
        FormattedText
            One line below the prompt.
        """
        params = "".join(f"  {name}={format_param(value)}" for name, value in self._session.params.items())
        return FormattedText([("", f" {self._session.name} · {self._session.task}{params}")])


class ShellCompleter(Completer):
    """Offers commands, names of parameters, and paths.

    Parameters
    ----------
    commands : Mapping[str, _Command]
        Commands by name.
    session : Session
        Knows the parameters and whether the model takes files.
    """

    def __init__(self, commands: Mapping[str, _Command], session: Session) -> None:
        self._commands: Mapping[str, _Command] = commands
        self._session: Session = session
        self._paths: PathCompleter = PathCompleter(expanduser=True)

    @override
    def get_completions(self, document: Document, complete_event: CompleteEvent) -> Iterator[Completion]:
        """Complete the line at the cursor.

        Parameters
        ----------
        document : Document
            The line.
        complete_event : CompleteEvent
            What asked for it.

        Yields
        ------
        Completion
            One possible continuation.
        """
        line = document.text_before_cursor
        name, space, rest = line.partition(" ")
        if name in ("/set", "/reset") and space:
            word = rest.rpartition(" ")[2]
            for param in self._session.engine.model.params_type.model_fields:
                if param.startswith(word):
                    yield Completion(param + ("=" if name == "/set" else ""), start_position=-len(word), display=param)
            return
        if name in ("/file", "/save") and space:
            yield from self._paths.get_completions(Document(rest), complete_event)
            return
        if line.startswith("/") and not space:
            for command, details in self._commands.items():
                if command.startswith(line):
                    yield Completion(command, start_position=-len(line), display_meta=details.help)
        if self._session.reader.takes_files and line:
            yield from self._paths.get_completions(Document(line), complete_event)


def read_pairs(words: Iterable[str]) -> dict[str, str]:
    """Read ``name=value`` pairs.

    Parameters
    ----------
    words : Iterable[str]
        The pairs.

    Returns
    -------
    dict[str, str]
        Values by name.

    Raises
    ------
    InvalidInputError
        If one has no ``=``.
    """
    pairs: dict[str, str] = {}
    for word in words:
        name, separator, value = word.partition("=")
        if not separator:
            raise InvalidInputError(f"Expected name=value, got {word!r}.")
        pairs[name] = value
    return pairs


def _split_words(text: str) -> list[str]:
    """Split the arguments of ``/set``.

    Parameters
    ----------
    text : str
        Pairs with spaces between them.

    Returns
    -------
    list[str]
        The pairs. A single one is taken as it is, so that JSON in it keeps
        its quotes and spaces: ``classes=[0, 5]``.
    """
    name, _, value = text.partition("=")
    if "=" not in value and not value.startswith(("'", '"')) and " " not in name:
        return [text]
    return shlex.split(text)
