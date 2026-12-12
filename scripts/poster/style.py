"""Colors and fonts of the A1 poster, shared by the figure scripts in scripts/poster/.

The poster uses Inter (text) and Space Grotesk (numbers, headings). Both are free fonts (SIL OFL) but not in
the repo: give their folder with --font-dir. Without them the figures use DejaVu Sans (comes with matplotlib).
"""
from pathlib import Path

from matplotlib import font_manager

PLUM = "#7a4a63"
SAGE = "#98a77a"
GREY = "#9a8f95"
TEXT = "#3e2333"
WHITE = "#ffffff"
DPI = 300


def load_fonts(font_dir: Path | None) -> tuple[str, str]:
    """Register the .ttf files in font_dir (and its subfolders) with matplotlib.
    Returns the names of the text font and the number font, with DejaVu Sans where one is missing."""
    if font_dir is not None:
        for path in sorted(Path(font_dir).rglob("*.ttf")):
            font_manager.fontManager.addfont(str(path))
    names = {font.name for font in font_manager.fontManager.ttflist}
    text = "Inter" if "Inter" in names else "DejaVu Sans"
    numbers = "Space Grotesk" if "Space Grotesk" in names else text
    return text, numbers
