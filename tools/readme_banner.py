"""Draw the README banners, ``docs/images/banner.png`` and ``banner-dark.png``.

An SVG composed here and rendered to 2560x1280, which is also GitHub's size
for a repository's social preview. The colors are those of the playground, so
that the page and the README look like one product. The picture shows how lines
of three pages share one batch; it is a diagram, not a measurement.

GitHub shows the banner about 830 pixels wide, a third of its size: text
smaller than 36 pixels here is not readable there.

Needs ``rsvg-convert`` (librsvg2-bin on Debian) and the Inter font::

    uv run python tools/readme_banner.py
"""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"

WIDTH, HEIGHT = 2560, 1280
LINES_PER_REQUEST = {"A": 5, "B": 2, "C": 3}
COMMANDS = [
    ("yolo11n.pt", "/v1/detect"),
    ("paddleocr", "/v1/ocr"),
    ("model.joblib", "/v1/classify"),
    ("my_model.py", "/v1/anything"),
]
SANS = "Inter, sans-serif"
MONO = "'DejaVu Sans Mono', monospace"


@dataclass(frozen=True)
class Theme:
    """Colors of one banner, taken from the playground's ``app.css``.

    Parameters
    ----------
    frame : str
        Background of the picture.
    panel : str
        Background of the card.
    ink : str
        Main text.
    muted : str
        Secondary text.
    line : str
        Hairlines and borders.
    accent : str
        The logo.
    on_accent : str
        What is drawn on the logo and on the lines of the batch.
    requests : dict[str, str]
        One color per request, so its lines can be followed into the batch.
    """

    frame: str
    panel: str
    ink: str
    muted: str
    line: str
    accent: str
    on_accent: str
    requests: dict[str, str]


THEMES = {
    "banner.png": Theme(
        frame="#f5f5f4",
        panel="#ffffff",
        ink="#1b1b1d",
        muted="#67676d",
        line="#e4e4e2",
        accent="#1f4ed8",
        on_accent="#ffffff",
        requests={"A": "#1f4ed8", "B": "#d9541e", "C": "#12875d"},
    ),
    "banner-dark.png": Theme(
        frame="#0d0d0f",
        panel="#151517",
        ink="#e7e7ea",
        muted="#97979f",
        line="#28282c",
        accent="#86a5ff",
        on_accent="#0d1220",
        requests={"A": "#86a5ff", "B": "#ff9a6b", "C": "#5fd0a3"},
    ),
}


def text(x: float, y: float, content: str, size: float, style: str = "") -> str:
    """Draw a line of text.

    Parameters
    ----------
    x : float
        Anchor position.
    y : float
        Baseline.
    content : str
        SVG markup; escape plain text first.
    size : float
        Font size in pixels.
    style : str
        More SVG attributes.

    Returns
    -------
    str
        A ``text`` element.
    """
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" {style}>{content}</text>'


def box(x: float, y: float, width: float, height: float, radius: float, style: str) -> str:
    """Draw a rounded rectangle.

    Parameters
    ----------
    x : float
        Left edge.
    y : float
        Top edge.
    width : float
        Width in pixels.
    height : float
        Height in pixels.
    radius : float
        Corner radius.
    style : str
        SVG attributes for fill and stroke.

    Returns
    -------
    str
        A ``rect`` element.
    """
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" rx="{radius}" {style}/>'


def icon(x: float, y: float, size: float, theme: Theme) -> str:
    """Draw the logo: three separate items entering one batch.

    Parameters
    ----------
    x : float
        Left edge.
    y : float
        Top edge.
    size : float
        Side of the tile.
    theme : Theme
        Colors.

    Returns
    -------
    str
        SVG markup.
    """
    color = theme.on_accent
    parts = [box(x, y, size, size, size * 0.24, f'fill="{theme.accent}"')]
    right = x + size * 0.60
    for row in (0.27, 0.50, 0.73):
        cy = y + size * row
        parts.append(
            f'<path d="M {x + size * 0.24:.1f} {cy:.1f} H {right:.1f}" stroke="{color}" stroke-opacity="0.75" '
            + f'stroke-width="{size * 0.05:.1f}"/>'
        )
        parts.append(f'<circle cx="{x + size * 0.24:.1f}" cy="{cy:.1f}" r="{size * 0.075:.1f}" fill="{color}"/>')
    parts.append(box(right, y + size * 0.18, size * 0.2, size * 0.64, size * 0.07, f'fill="{color}"'))
    return "".join(parts)


def commands(x: float, y: float, width: float, theme: Theme) -> str:
    """Draw what one can serve, with the endpoint each command gives.

    Parameters
    ----------
    x : float
        Left edge.
    y : float
        Baseline of the first command.
    width : float
        Distance to the right edge of the endpoints.
    theme : Theme
        Colors.

    Returns
    -------
    str
        SVG markup.
    """
    parts: list[str] = []
    for index, (model, endpoint) in enumerate(COMMANDS):
        baseline = y + index * 84
        parts.append(
            f'<path d="M {x} {baseline - 54} h {width}" stroke="{theme.line}" stroke-width="2.5"/>'
            + text(
                x,
                baseline,
                f'<tspan fill="{theme.muted}">anybatch serve</tspan> <tspan font-weight="700">{escape(model)}</tspan>',
                37,
                f'fill="{theme.ink}" font-family="{MONO}"',
            )
            + text(
                x + width,
                baseline,
                escape(endpoint),
                37,
                f'fill="{theme.muted}" font-family="{MONO}" text-anchor="end"',
            )
        )
    return "".join(parts)


def mixed_lines() -> list[tuple[str, int]]:
    """Order the lines the way the batcher does: requests take turns.

    Returns
    -------
    list[tuple[str, int]]
        Request name and the number of the line in it, by place in the batch.
    """
    longest = max(LINES_PER_REQUEST.values())
    return [(name, line) for line in range(longest) for name, count in LINES_PER_REQUEST.items() if line < count]


def card(x: float, y: float, width: float, height: float, theme: Theme) -> str:
    """Draw the diagram: lines of three pages on the left, one batch on the right.

    Parameters
    ----------
    x : float
        Left edge.
    y : float
        Top edge.
    width : float
        Width of the card.
    height : float
        Height of the card.
    theme : Theme
        Colors.

    Returns
    -------
    str
        SVG markup.
    """
    parts = [box(x, y, width, height, 28, f'fill="{theme.panel}" stroke="{theme.line}" stroke-width="2.5"')]
    left, right = x + 56, x + width - 56
    top, bottom = y + 136, y + height - 56
    page_width, batch_width = 360, 330
    batch_left = right - batch_width
    title = f'fill="{theme.ink}" font-weight="600"'
    parts.append(text(left, y + 88, "3 requests", 42, title))
    parts.append(text(batch_left, y + 88, "1 batch", 42, title))

    # Pages are as high as their text, so that all lines have one spacing.
    order = mixed_lines()
    gap, padding = 28, 34
    pitch = (bottom - top - 2 * gap - 6 * padding) / len(order)
    starts: dict[tuple[str, int], float] = {}
    page_top = top
    for name, count in LINES_PER_REQUEST.items():
        color, page_height = theme.requests[name], count * pitch + 2 * padding
        parts.append(
            box(left, page_top, page_width, page_height, 18, f'fill="{color}" fill-opacity="0.09" stroke="none"')
        )
        parts.append(text(left + 34, page_top + page_height / 2 + 20, name, 56, f'fill="{color}" font-weight="700"'))
        for line in range(count):
            center = page_top + padding + (line + 0.5) * pitch
            starts[name, line] = center
            line_width = (230, 180, 210)[line % 3]
            parts.append(box(left + 100, center - 9, line_width, 18, 9, f'fill="{color}"'))
        page_top += page_height + gap

    slot = (bottom - top) / len(order)
    curves, slots = [], []
    for index, (name, line) in enumerate(order):
        color, center = theme.requests[name], top + (index + 0.5) * slot
        begin, middle = left + page_width, (left + page_width + batch_left) / 2
        curves.append(
            f'<path d="M {begin} {starts[name, line]:.1f} C {middle} {starts[name, line]:.1f} {middle} {center:.1f} '
            + f'{batch_left} {center:.1f}" fill="none" stroke="{color}" stroke-width="5" stroke-opacity="0.55"/>'
        )
        slots.append(box(batch_left, center - slot / 2 + 5, batch_width, slot - 10, 14, f'fill="{color}"'))
        slots.append(text(batch_left + 28, center + 14, name, 38, f'fill="{theme.on_accent}" font-weight="700"'))
    return "".join([*parts, *curves, *slots])


def banner(theme: Theme) -> str:
    """Compose the whole picture.

    Parameters
    ----------
    theme : Theme
        Colors.

    Returns
    -------
    str
        An SVG document.
    """
    tagline = ["Serve any model that", "is not an LLM, with", "batching built in"]
    body = [
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="{theme.frame}"/>',
        icon(96, 104, 128, theme),
        text(256, 206, "anybatch", 112, f'fill="{theme.ink}" font-weight="700" letter-spacing="-3"'),
        *(
            text(96, 420 + index * 116, line, 104, f'fill="{theme.ink}" font-weight="600" letter-spacing="-3"')
            for index, line in enumerate(tagline)
        ),
        text(96, 772, "OCR, YOLO, BERT, embeddings, classic ML", 46, f'fill="{theme.muted}"'),
        commands(96, 920, 1104, theme),
        card(1296, 88, 1176, 1104, theme),
    ]
    root = f'xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" font-family="{SANS}"'
    return f"<svg {root}>{''.join(body)}</svg>"


def main() -> None:
    """Render the banners into the repository."""
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise SystemExit("rsvg-convert is missing; install librsvg2-bin (Debian) or librsvg (macOS).")
    IMAGES.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for name, theme in THEMES.items():
            source, output = Path(folder) / "banner.svg", IMAGES / name
            _ = source.write_text(banner(theme), encoding="utf-8")
            _ = subprocess.run([converter, "--format", "png", "--output", str(output), str(source)], check=True)
            print(output.relative_to(ROOT))


if __name__ == "__main__":
    main()
