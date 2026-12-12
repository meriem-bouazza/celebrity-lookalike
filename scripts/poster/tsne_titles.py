"""Abbildung 1: the existing t-SNE picture with large German titles.

No new t-SNE and no model run: the three plot panels are cut out of
results/figures/embeddings_tsne.png unchanged. Only the old English titles
and the footnote are dropped, and new titles are drawn above the panels.
"""
import argparse
from pathlib import Path

from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from style import TEXT, load_fonts

SOURCE = Path("results/figures/embeddings_tsne.png")
OUT = Path("docs/poster/figures/embeddings_tsne_de.png")
# Panel frames in the 2400 x 900 source picture (x0, x1); all share the same rows.
PANELS = [(30, 791), (820, 1581), (1610, 2371)]
TOP, BOTTOM = 69, 835
TITLES = ["Ohne Training (ImageNet)", "Cross-Entropy, N = 20", "ArcFace, N = 20"]
TITLE_PX = 60  # about 2x the old titles (old "No training (ImageNet)": 358 px wide)
BAND = 100  # room for the titles
GAP = 50


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--font-dir", type=Path, default=None)
    args = parser.parse_args()

    source = Image.open(SOURCE).convert("RGB")
    width = sum(x1 - x0 for x0, x1 in PANELS) + GAP * (len(PANELS) - 1)
    out = Image.new("RGB", (width, BAND + BOTTOM - TOP), "white")
    draw = ImageDraw.Draw(out)
    name, _ = load_fonts(args.font_dir)
    path = font_manager.findfont(font_manager.FontProperties(family=name, weight="normal"))
    font = ImageFont.truetype(path, TITLE_PX)

    x = 0
    for (x0, x1), title in zip(PANELS, TITLES):
        out.paste(source.crop((x0, TOP, x1, BOTTOM)), (x, BAND))
        draw.text((x, BAND - 16), title, font=font, fill=TEXT, anchor="ls")
        x += x1 - x0 + GAP
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.save(OUT, dpi=(200, 200))
    print(OUT, out.size)


if __name__ == "__main__":
    main()
