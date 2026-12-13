"""Poster figure 2: a 2D sketch of what the ArcFace margin does (no data, no photos).

Left "Cross-Entropy": two classes on the unit circle, their centers W1 and W2 as arrows, the decision boundary
exactly in the middle. Right "ArcFace": the same classes, but each class keeps an angle m away from the
boundary (shaded), so the points lie closer to their center. The points are drawn at random with a fixed seed.

Usage:
    python scripts/poster/arcface_margin.py --font-dir <folder with Inter and Space Grotesk .ttf files>
Writes docs/poster/figures/arcface_margin.png (1800 x 600 px, 300 dpi; little empty space, so it fits the poster).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Wedge  # noqa: E402

from style import DPI, GREY, PLUM, SAGE, TEXT, WHITE, load_fonts  # noqa: E402

CENTERS = (55.0, 125.0)  # angles of W1 and W2 in degrees; the boundary is at 90
MARGIN = 15.0  # m in the sketch (degrees), only for the picture
SPREAD = {"ce": 20.0, "arc": 4.5}  # how far the points lie around their center (degrees)
POINTS = 7  # points per class


def class_angles(rng: np.random.Generator, center: float, spread: float, limit: float) -> np.ndarray:
    """POINTS angles around center; none closer to the boundary (90) than limit degrees."""
    angles = center + rng.normal(0, spread, POINTS)
    side = np.sign(90 - center)  # +1 for W1 (right of the boundary), -1 for W2
    return np.where(side * (90 - angles) < limit, 90 - side * limit, angles)


def panel(ax, title: str, spread: float, margin: float, rng: np.random.Generator, numbers_font: str) -> None:
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.08, 1.46)
    ax.axis("off")
    ax.set_title(title, fontsize=17, color=TEXT, fontfamily=numbers_font, fontweight="bold", pad=4)
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color=GREY, lw=1.2, zorder=1)  # the unit circle
    if margin:  # the shaded margin m on both sides of the boundary
        for start, color in ((90 - margin, PLUM), (90, SAGE)):
            ax.add_patch(Wedge((0, 0), 1.18, start, start + margin, color=color, alpha=0.22, lw=0, zorder=0))
    ax.plot([0, 0], [0, 1.25], color=GREY, lw=1.6, ls=(0, (4, 3)), zorder=2)  # the decision boundary
    ax.text(0, 1.29, "Grenze", ha="center", va="bottom", fontsize=11, color=GREY)
    for k, (center, color) in enumerate(zip(CENTERS, (PLUM, SAGE)), start=1):
        angles = class_angles(rng, center, spread, margin + 3)
        rad = np.radians(angles)
        ax.scatter(np.cos(rad), np.sin(rad), s=46, color=color, edgecolor=WHITE, linewidth=1.0, zorder=4)
        c = np.radians(center)
        ax.annotate("", xy=(np.cos(c), np.sin(c)), xytext=(0, 0), zorder=3,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=color, lw=2.2))
        # the name outside the circle, beyond the arrow's tip, so it does not cover the points
        ax.text(1.27 * np.cos(c), 1.27 * np.sin(c), f"$W_{k}$", ha="center", va="center", fontsize=15, color=color)
        if k == 1:  # θ: the angle between W1 and one of its points
            far = angles[np.argmax(np.abs(angles - center))]
            low, high = sorted((center, far))
            ax.add_patch(Arc((0, 0), 1.1, 1.1, theta1=low, theta2=high, color=TEXT, lw=1.4, zorder=3))
            ax.plot([0, np.cos(np.radians(far))], [0, np.sin(np.radians(far))], color=TEXT, lw=0.9,
                    ls=(0, (2, 2)), zorder=2)
            # θ in the arc; next to it when the arc is too small for the letter (ArcFace)
            mid = np.radians((low + high) / 2 if high - low > 14 else low - 7)
            ax.text(0.68 * np.cos(mid), 0.68 * np.sin(mid), r"$\theta$", ha="center", va="center", fontsize=15,
                    color=TEXT)
    if margin:  # label m in both shaded parts
        for mid in (90 - margin / 2, 90 + margin / 2):
            m = np.radians(mid)
            ax.text(1.06 * np.cos(m), 1.06 * np.sin(m) - 0.02, "$m$", ha="center", va="top", fontsize=14,
                    color=TEXT)
    ax.scatter([0], [0], s=14, color=TEXT, zorder=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--font-dir", type=Path, default=None, help="folder with the Inter and Space Grotesk .ttf files")
    parser.add_argument("--out", type=Path, default=Path("docs/poster/figures/arcface_margin.png"))
    args = parser.parse_args()
    text_font, numbers_font = load_fonts(args.font_dir)
    plt.rcParams.update({"font.family": text_font, "mathtext.fontset": "dejavusans", "text.color": TEXT})
    fig, axes = plt.subplots(1, 2, figsize=(1800 / DPI, 600 / DPI), facecolor=WHITE)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01, wspace=0.06)
    rng = np.random.default_rng(7)
    panel(axes[0], "Cross-Entropy", SPREAD["ce"], 0.0, rng, numbers_font)
    panel(axes[1], "ArcFace", SPREAD["arc"], MARGIN, rng, numbers_font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=DPI, facecolor=WHITE)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
