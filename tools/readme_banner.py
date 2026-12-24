"""Draw the README banner, ``docs/images/banner.png``.

An SVG composed here and rendered to 2560x1280, which is also GitHub's size
for a repository's social preview. The card shows how lines of three pages
share batches; it is a diagram, not a measurement. Replace it with benchmark
results once there are any.

Needs ``rsvg-convert`` (librsvg2-bin on Debian) and the Inter font::

    uv run --with pillow python tools/readme_banner.py
"""

import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "images" / "banner.png"

WIDTH, HEIGHT = 2560, 1280
INK, MUTED, LINE, PANEL = "#14171c", "#5b6472", "#e3e6eb", "#f5f7fb"
ACCENT = "#1f4ed8"
# One color per request, so its items can be followed through the batches.
REQUESTS = {"A": "#1f4ed8", "B": "#eb6834", "C": "#17a673"}
LINES_PER_REQUEST = {"A": 5, "B": 2, "C": 3}
SANS = "Inter, sans-serif"
MONO = "'DejaVu Sans Mono', monospace"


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


def label_width(label: str, size: int) -> float:
    """Measure a label in Inter Medium, so that its pill fits.

    Parameters
    ----------
    label : str
        Text of the pill.
    size : int
        Font size in pixels.

    Returns
    -------
    float
        Width in pixels.
    """
    from PIL import ImageFont  # pyright: ignore[reportMissingImports] - provided by `uv run --with pillow`

    command = ["fc-match", "-f", "%{file}", "Inter:medium"]
    font_file = subprocess.run(command, capture_output=True, text=True, check=True).stdout
    return float(ImageFont.truetype(font_file, size).getlength(label))


def icon(x: float, y: float, size: float) -> str:
    """Draw the logo: three separate items entering one batch.

    Parameters
    ----------
    x : float
        Left edge.
    y : float
        Top edge.
    size : float
        Side of the tile.

    Returns
    -------
    str
        SVG markup.
    """
    parts = [box(x, y, size, size, size * 0.24, 'fill="url(#tile)"')]
    right = x + size * 0.60
    for row in (0.27, 0.50, 0.73):
        cy = y + size * row
        parts.append(
            f'<path d="M {x + size * 0.24:.1f} {cy:.1f} H {right:.1f}" stroke="#fff" stroke-opacity="0.75" '
            + f'stroke-width="{size * 0.05:.1f}"/>'
        )
        parts.append(f'<circle cx="{x + size * 0.24:.1f}" cy="{cy:.1f}" r="{size * 0.075:.1f}" fill="#fff"/>')
    parts.append(box(right, y + size * 0.18, size * 0.2, size * 0.64, size * 0.07, 'fill="#fff"'))
    return "".join(parts)


def pills(x: float, y: float, rows: list[list[str]]) -> str:
    """Draw rows of labels with a dot.

    Parameters
    ----------
    x : float
        Left edge of every row.
    y : float
        Top of the first row.
    rows : list[list[str]]
        Labels by row.

    Returns
    -------
    str
        SVG markup.
    """
    parts: list[str] = []
    for index, labels in enumerate(rows):
        left, top = x, y + index * 118
        for label in labels:
            width = label_width(label, 38) + 114
            parts.append(box(left, top, width, 92, 46, f'fill="#fff" stroke="{LINE}" stroke-width="2.5"'))
            parts.append(f'<circle cx="{left + 42:.1f}" cy="{top + 46:.1f}" r="9" fill="{ACCENT}"/>')
            parts.append(text(left + 70, top + 60, escape(label), 38, f'fill="{INK}" font-weight="500"'))
            left += width + 28
    return "".join(parts)


def mixed_lines() -> list[str]:
    """Order the lines the way the batcher does: requests take turns.

    Returns
    -------
    list[str]
        Request name of each line in the recognition batch.
    """
    left = dict(LINES_PER_REQUEST)
    order: list[str] = []
    while any(left.values()):
        for name in left:
            if left[name]:
                left[name] -= 1
                order.append(name)
    return order


def card(x: float, y: float, width: float, height: float) -> str:
    """Draw the diagram: pages, a detection batch, a recognition batch.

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

    Returns
    -------
    str
        SVG markup.
    """
    parts = [box(x, y, width, height, 40, f'fill="#fff" stroke="{LINE}" stroke-width="2" filter="url(#shadow)"')]
    middle = x + width / 2
    left, inner = x + 60, width - 120

    def arrow(top: float) -> None:
        """Draw a short arrow down the middle of the card.

        Parameters
        ----------
        top : float
            Where it starts.
        """
        parts.append(f'<path d="M {middle} {top} v 44" stroke="{MUTED}" stroke-width="5" stroke-linecap="round"/>')
        parts.append(
            f'<path d="M {middle - 14} {top + 32} l 14 16 l 14 -16" fill="none" stroke="{MUTED}" '
            + 'stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def stage(top: float, panel_height: float, name: str, note: str) -> None:
        """Draw the panel of a stage with its name and batch size.

        Parameters
        ----------
        top : float
            Top edge.
        panel_height : float
            Height of the panel.
        name : str
            Method name.
        note : str
            Batch size.
        """
        parts.append(box(left, top, inner, panel_height, 28, f'fill="{PANEL}" stroke="{LINE}" stroke-width="2"'))
        parts.append(text(left + 36, top + 60, name, 34, f'fill="{INK}" font-weight="600" font-family="{MONO}"'))
        parts.append(text(left + inner - 36, top + 60, note, 30, f'fill="{MUTED}" text-anchor="end"'))

    # Requests: a page each, with as many lines as it has.
    parts.append(text(left, y + 78, "3 requests at once", 34, f'fill="{INK}" font-weight="600"'))
    page_width, gap = 280, (inner - 3 * 280) / 2
    for index, (name, color) in enumerate(REQUESTS.items()):
        px, py = left + index * (page_width + gap), y + 112
        parts.append(box(px, py, page_width, 170, 20, f'fill="{color}" fill-opacity="0.10" stroke="{color}"'))
        parts.append(text(px + 28, py + 102, name, 50, f'fill="{color}" font-weight="700"'))
        for line in range(LINES_PER_REQUEST[name]):
            parts.append(box(px + 90, py + 26 + line * 26, 150 - 22 * (line % 3), 13, 6.5, f'fill="{color}"'))
    arrow(y + 304)

    stage(y + 374, 190, "detect()", "1 batch of 3 pages")
    for index, (name, color) in enumerate(REQUESTS.items()):
        px = middle - 162 + index * 114
        parts.append(box(px, y + 458, 96, 82, 16, f'fill="{color}"'))
        parts.append(text(px + 48, y + 513, name, 40, 'fill="#fff" font-weight="700" text-anchor="middle"'))
    arrow(y + 582)

    order = mixed_lines()
    stage(y + 652, 318, "recognize()", f"1 batch of {len(order)} lines")
    columns = 2
    line_width = (inner - 72 - 28) / columns
    for index, name in enumerate(order):
        px = left + 36 + (index % columns) * (line_width + 28)
        py = y + 742 + (index // columns) * 43
        parts.append(box(px, py, line_width, 31, 10, f'fill="{REQUESTS[name]}"'))
        parts.append(text(px + 16, py + 23, name, 22, 'fill="#fff" font-weight="700"'))
    return "".join(parts)


def banner() -> str:
    """Compose the whole picture.

    Returns
    -------
    str
        An SVG document.
    """
    accent = f'fill="{ACCENT}" font-weight="600"'
    tagline = [
        f"<tspan {accent}>Async dynamic batching</tspan> for",
        f"<tspan {accent}>models that are not LLMs</tspan>:",
        "OCR, YOLO, classifiers, classic ML,",
        "and your own",
    ]
    body = [
        '<defs><radialGradient id="glow" cx="0.85" cy="0.1" r="0.9"><stop offset="0" stop-color="#e6ecfb"/>',
        '<stop offset="1" stop-color="#f5f6f9"/></radialGradient>',
        '<linearGradient id="tile" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3b6cf0"/>',
        '<stop offset="1" stop-color="#1a3fb0"/></linearGradient>',
        '<filter id="shadow" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="18" ',
        'stdDeviation="28" flood-color="#1f2a44" flood-opacity="0.10"/></filter></defs>',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="url(#glow)"/>',
        icon(160, 236, 170),
        text(372, 372, "anybatch", 150, f'fill="{INK}" font-weight="800" letter-spacing="-4"'),
        *(text(160, 580 + index * 72, line, 54, 'fill="#2a3140"') for index, line in enumerate(tagline)),
        pills(160, 880, [["Any runtime", "Multi-stage models"], ["Fair queues", "Typed Python API"]]),
        card(1340, 130, 1080, 1020),
    ]
    root = f'xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" font-family="{SANS}"'
    return f"<svg {root}>{''.join(body)}</svg>"


def main() -> None:
    """Render the banner into the repository."""
    converter = shutil.which("rsvg-convert")
    if converter is None:
        raise SystemExit("rsvg-convert is missing; install librsvg2-bin (Debian) or librsvg (macOS).")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "banner.svg"
        _ = source.write_text(banner(), encoding="utf-8")
        _ = subprocess.run([converter, "--format", "png", "--output", str(OUTPUT), str(source)], check=True)
    print(OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
