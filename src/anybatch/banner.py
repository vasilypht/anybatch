"""The logo and the main facts, shown to a person who starts anybatch.

Only on a terminal: programs read what the commands print, and may collect the
logs of the server.
"""

import platform
import sys
from collections.abc import Mapping
from importlib.metadata import version

from rich.color import Color, blend_rgb
from rich.console import Console
from rich.style import Style
from rich.table import Table
from rich.text import Text

from anybatch.config import EngineMode, ServerConfig

# Three requests and their places in a batch, as in the logo of the project.
# With gaps: a solid bar would read as the letter I before the name.
_ICON = ("●━━ ██", "      ", "●━━ ██", "      ", "●━━ ██")
_NAME = (
    " █████  ███    ██ ██    ██ ██████   █████  ████████  ██████ ██   ██",
    "██   ██ ████   ██  ██  ██  ██   ██ ██   ██    ██    ██      ██   ██",
    "███████ ██ ██  ██   ████   ██████  ███████    ██    ██      ███████",
    "██   ██ ██  ██ ██    ██    ██   ██ ██   ██    ██    ██      ██   ██",
    "██   ██ ██   ████    ██    ██████  ██   ██    ██     ██████ ██   ██",
)
# Between those of docs/images/banner.png and its dark version, to be readable
# on terminals of both kinds.
_BLUE, _ORANGE, _GREEN = "#5b82f5", "#e8713c", "#27a376"
_REQUESTS = (_BLUE, _BLUE, _ORANGE, _ORANGE, _GREEN)
_GAP = "   "


def print_banner(console: Console, facts: Mapping[str, str] | None = None) -> None:
    """Print the logo, the versions, and some facts, if a person is watching.

    Parameters
    ----------
    console : Console
        Where to print; nothing is printed if it is not a terminal.
    facts : Mapping[str, str] | None
        Lines to add, by their names.
    """
    if not console.is_terminal:
        return
    console.print()
    # Old consoles of Windows have encodings without these characters.
    if console.encoding.lower().startswith("utf"):
        console.print(_draw_logo(console.width), end="\n\n")
    table = Table(box=None, show_header=False, pad_edge=False)
    table.add_column(style="dim")
    # fold: a link that is cut off with an ellipsis cannot be opened.
    table.add_column(overflow="fold")
    table.add_row("anybatch", Text(f"{version('anybatch')}, Python {platform.python_version()}"))
    for name, value in (facts or {}).items():
        table.add_row(name, Text(value))
    console.print(table)
    console.print()


def print_server_banner(config: ServerConfig, model_name: str, task: str, *, prepares_ahead: bool) -> None:
    """Print the banner of a server to stderr, which has no logs.

    Parameters
    ----------
    config : ServerConfig
        Settings of the server.
    model_name : str
        Name of the model in the API.
    task : str
        Task of the model, which names the endpoint.
    prepares_ahead : bool
        Whether a batch is prepared while the GPU computes another one.
    """
    facts = {"model": f"{model_name} · {task}"}
    if config.api_server_count > 1:
        facts["engine"] = f"own process, {config.api_server_count} API servers"
    elif config.engine is EngineMode.PROCESS:
        facts["engine"] = "own process"
    facts["prepare ahead"] = "on" if prepares_ahead else "off"
    # Port 0 means any free one, which is known only later, from the log.
    if config.port:
        # The address for all interfaces cannot be opened in a browser.
        host = "localhost" if config.host in ("0.0.0.0", "::") else config.host
        address = f"http://{f'[{host}]' if ':' in host else host}:{config.port}"
        facts["API"] = f"{address}/v1/{task}"
        if config.docs:
            facts["docs"] = f"{address}/docs"
            if config.playground:
                facts["playground"] = f"{address}/playground"
    print_banner(Console(file=sys.stderr, highlight=False), facts)


def _draw_logo(width: int) -> Text:
    """Draw the icon and the name.

    Parameters
    ----------
    width : int
        Columns of the terminal.

    Returns
    -------
    Text
        Five lines. If the large letters do not fit, the name is plain text
        beside the icon.
    """
    is_wide = width > len(_ICON[0] + _GAP + _NAME[0])
    start, end = Color.parse(_BLUE).get_truecolor(), Color.parse(_GREEN).get_truecolor()
    lines: list[Text] = []
    for row, icon in enumerate(_ICON):
        line = Text.assemble((icon, _REQUESTS[row]), _GAP)
        if is_wide:
            for column, character in enumerate(_NAME[row]):
                color = Color.from_triplet(blend_rgb(start, end, column / len(_NAME[row])))
                _ = line.append(character, Style(color=color))
        elif row == len(_ICON) // 2:
            _ = line.append("anybatch", "bold")
        lines.append(line)
    return Text("\n").join(lines)
