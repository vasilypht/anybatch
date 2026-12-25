"""What the terminal shows while the model loads and runs.

Results go to stdout. Everything else goes to stderr unless stdout is a
terminal, so ``anybatch run ... > results.txt`` still shows the progress and
the file has nothing but results.
"""

import contextlib
import io
import sys
from collections.abc import Generator, Sequence
from pathlib import Path
from typing import override

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from anybatch.console.files import ResultWriter
from anybatch.console.inputs import Item
from anybatch.console.session import Result, Session, Summary
from anybatch.console.view import describe_summary, format_speed, show_result


class LogStream(io.TextIOBase):
    """Writes to whatever ``sys.stderr`` is at the moment.

    While a progress bar is shown, rich replaces ``sys.stderr`` to print lines
    above the bar. A log handler that kept the original would break the bar.
    """

    @override
    def write(self, text: str, /) -> int:
        """Write text.

        Parameters
        ----------
        text : str
            Text of any length.

        Returns
        -------
        int
            Number of characters written.
        """
        _ = sys.stderr.write(text)
        return len(text)

    @override
    def isatty(self) -> bool:
        """Tell whether the current stream can show colors.

        Returns
        -------
        bool
            ``True`` for a terminal.
        """
        return sys.stderr.isatty()

    @override
    def flush(self) -> None:
        """Flush the current stream."""
        _ = sys.stderr.flush()


class _SpeedColumn(ProgressColumn):
    """Inputs per second."""

    @override
    def render(self, task: Task) -> Text:
        """Show the speed.

        Parameters
        ----------
        task : Task
            Task of the bar.

        Returns
        -------
        Text
            Empty until something has finished.
        """
        return Text("" if task.speed is None else f"{format_speed(task.speed)}/s", "cyan")


class Screen:
    """Prints results, spinners, and progress bars without mixing them up.

    Parameters
    ----------
    output : Console | None
        Console for results; stdout by default.

    Attributes
    ----------
    output : Console
        Console for results.
    status : Console
        Console for everything else.
    """

    def __init__(self, output: Console | None = None) -> None:
        # With the file given, rich does not follow sys.stdout, which is
        # redirected while the model runs.
        self.output: Console = output or Console(file=sys.stdout, highlight=False)
        # One console for both on a terminal: only then can rich keep the bar
        # below the results.
        self.status: Console = self.output if self.output.is_terminal else Console(file=sys.stderr, highlight=False)

    @contextlib.contextmanager
    def loading(self, name: str) -> Generator[None, None, None]:
        """Show that the model is loading.

        Parameters
        ----------
        name : str
            Name of the model.

        Yields
        ------
        None
            Load the model inside the block.
        """
        with self._progress(TextColumn("[dim]weights are downloaded the first time"), TimeElapsedColumn()) as progress:
            _ = progress.add_task(f"Loading {name}", total=None)
            with contextlib.redirect_stdout(sys.stderr):
                yield

    async def run(
        self,
        session: Session,
        items: Sequence[Item],
        *,
        save_to: Path | None = None,
        as_json: bool = False,
        keep: list[Result] | None = None,
    ) -> Summary:
        """Run inputs and show how it goes.

        Parameters
        ----------
        session : Session
            The model.
        items : Sequence[Item]
            The inputs.
        save_to : Path | None
            Where to save the results as well. Those of several inputs are
            then not printed, except errors.
        as_json : bool
            Print JSON lines instead of the readable view.
        keep : list[Result] | None
            Receives the results.

        Returns
        -------
        Summary
            How the run went.
        """
        is_batch = len(items) > 1
        columns = (
            [BarColumn(), MofNCompleteColumn(), _SpeedColumn(), TimeElapsedColumn(), TimeRemainingColumn()]
            if is_batch
            else []
        )
        writer = None if save_to is None else ResultWriter(session, save_to, items)
        with writer or contextlib.nullcontext(), self._progress(*columns) as progress:
            bar = progress.add_task("Running", total=len(items) if is_batch else None)

            def on_result(result: Result) -> None:
                """Print, save, and count a result.

                Parameters
                ----------
                result : Result
                    The next result.
                """
                if as_json:
                    # soft_wrap: a line stays one line, however long it is.
                    self.output.print(Text(result.to_json()), soft_wrap=True)
                elif writer is None or not is_batch or result.error is not None:
                    show_result(self.output, result, has_name=is_batch)
                if writer is not None:
                    writer.write(result)
                if keep is not None:
                    keep.append(result)
                progress.advance(bar)

            with contextlib.redirect_stdout(sys.stderr):
                summary = await session.run(items, on_result)
        self.status.print(describe_summary(summary))
        if writer is not None:
            self.status.print(Text(f"Saved to {writer.path}", "green"), soft_wrap=True)
        return summary

    def _progress(self, *columns: ProgressColumn) -> Progress:
        """Create a spinner that disappears when its block ends.

        Parameters
        ----------
        *columns : ProgressColumn
            What to show after the description.

        Returns
        -------
        Progress
            Use it as a context manager. Shows nothing if the output is not a
            terminal.
        """
        return Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            *(columns or ()),
            console=self.status,
            transient=True,
            disable=not self.status.is_terminal,
        )
