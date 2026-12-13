"""Poster figure: the pipeline on your own photo.

MTCNN runs with the demo's code and settings (app.detected: largest face, probability at least 0.9, aligned
to 112 x 112 px). The picture shows (a) the photo with MTCNN's face box, (b) the aligned face as it goes into
the network, with the 5 face points where the alignment puts them (the same transform as the face, drawn with
lines like app.draw_points), then boxes for ResNet-18, the 512 numbers and the most similar celebrity (text
only, no celebrity photo).

Usage:
    python scripts/poster/pipeline_figure.py --font-dir <folder with Inter and Space Grotesk .ttf files>
Writes docs/poster/figures/pipeline.png (2760 x 640 px, 300 dpi).
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
import app  # noqa: E402  the demo itself, so the face is found and aligned the same way
from whoisit.data import align  # noqa: E402

from style import DPI, PLUM, SAGE, TEXT, WHITE, load_fonts  # noqa: E402

FIGURES = Path("docs/poster/figures")
BOX_FILL = "#f3f6ef"  # like the boxes on the poster
WIDTH, HEIGHT = 2760, 640  # px
TOP, ROW = 20, 520  # px: top of the row and its height
PHOTO_W = 624  # px, photo (a) shown with aspect 1.2
FACE = 420  # px, aligned face (b)
ARROW = 100  # px between two items
BOXES = [("ResNet-18", 400), ("512 Zahlen", 400), ("ähnlichster\nPromi", 420)]
LABELS = ["(a) Gesicht finden", "(b) ausgerichtet", "(c) Netz", "(d) Embedding", "(e) Suche"]
# the 5 points: eyes, nose, mouth corners, and the lines between them, as app.draw_points draws them
POINT_LINES = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]


def face_box(image: np.ndarray, points: np.ndarray, device: str) -> np.ndarray:
    """MTCNN's box (x1, y1, x2, y2) of the face whose 5 points the demo used."""
    with torch.no_grad():
        boxes, _, all_points = align._get_detector(device).detect(Image.fromarray(image), landmarks=True)
    all_points = np.asarray(all_points, dtype=np.float32)
    i = int(np.argmin(np.abs(all_points - points[None]).sum(axis=(1, 2))))
    return np.asarray(boxes[i], dtype=np.float32)


def crop_around(image: np.ndarray, box: np.ndarray, aspect: float) -> tuple[np.ndarray, float, float]:
    """The largest crop with the given aspect (width / height), centered on the face box (a landscape photo
    keeps its full height, a portrait photo its full width). Returns the crop and its left / top offset."""
    height, width = image.shape[:2]
    w = min(width, height * aspect)
    h = w / aspect
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    left = int(min(max(x - w / 2, 0), width - w))
    top = int(min(max(y - h / 2, 0), height - h))
    return image[top:top + int(h), left:left + int(w)], left, top


def arrow(ax, x0: float, x1: float, y: float) -> None:
    ax.add_patch(FancyArrowPatch((x0 + 16, y), (x1 - 16, y), arrowstyle="-|>", mutation_scale=22, lw=3,
                                 color=SAGE, zorder=3))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photo", type=Path, default=FIGURES / "example_face.jpg")
    parser.add_argument("--font-dir", type=Path, default=None, help="folder with the Inter and Space Grotesk .ttf files")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=FIGURES / "pipeline.png")
    args = parser.parse_args()
    text_font, numbers_font = load_fonts(args.font_dir)

    image = align.load_image(args.photo)
    found = app.detected(image, args.device)
    if found is None:
        raise SystemExit("No face found in the photo.")
    aligned, points = found
    box = face_box(image, points, args.device)
    photo, left, top = crop_around(image, box, PHOTO_W / ROW)
    scale = PHOTO_W / photo.shape[1]

    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=WHITE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)  # y goes down, like on the screen
    ax.axis("off")
    middle = TOP + ROW / 2
    centers = []

    # (a) the photo with the face box
    x = (WIDTH - PHOTO_W - FACE - sum(w for _, w in BOXES) - 4 * ARROW) / 2
    ax.imshow(photo, extent=(x, x + PHOTO_W, TOP + ROW, TOP), zorder=1)
    bx = x + (box[[0, 2]] - left) * scale
    by = TOP + (box[[1, 3]] - top) * scale
    ax.add_patch(Rectangle((bx[0], by[0]), bx[1] - bx[0], by[1] - by[0], fill=False, edgecolor=SAGE, lw=3, zorder=2))
    centers.append(x + PHOTO_W / 2)
    x += PHOTO_W
    arrow(ax, x, x + ARROW, middle)
    x += ARROW

    # (b) the aligned face, 112 x 112 px, shown with its pixels, and the 5 points moved by the same transform
    ax.imshow(aligned, extent=(x, x + FACE, middle + FACE / 2, middle - FACE / 2), interpolation="nearest", zorder=1)
    matrix = align.similarity_transform(points)
    moved = points @ matrix[:, :2].T + matrix[:, 2]  # in the 112 x 112 px face
    px = x + moved[:, 0] * FACE / align.OUTPUT_SIZE
    py = middle - FACE / 2 + moved[:, 1] * FACE / align.OUTPUT_SIZE
    for a, b in POINT_LINES:
        ax.plot([px[a], px[b]], [py[a], py[b]], color=app.YOU_COLOR, lw=1.2, solid_capstyle="round", zorder=2)
    ax.scatter(px, py, s=22, color=app.YOU_COLOR, edgecolors=WHITE, linewidths=1.0, zorder=3)
    centers.append(x + FACE / 2)
    x += FACE

    # (c) to (e): text boxes
    for i, (text, w) in enumerate(BOXES):
        arrow(ax, x, x + ARROW, middle)
        x += ARROW
        h = 230
        ax.add_patch(FancyBboxPatch((x, middle - h / 2), w, h, boxstyle="round,pad=0,rounding_size=30",
                                    facecolor=BOX_FILL, edgecolor=SAGE, lw=3, zorder=2))
        ax.text(x + w / 2, middle, text, ha="center", va="center", fontsize=16, color=PLUM if i == 2 else TEXT,
                fontfamily=numbers_font, fontweight="bold", linespacing=1.1, zorder=3)
        centers.append(x + w / 2)
        x += w

    for cx, label in zip(centers, LABELS):
        ax.text(cx, TOP + ROW + 22, label, ha="center", va="top", fontsize=15, color=TEXT, fontfamily=text_font,
                linespacing=1.15)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=DPI, facecolor=WHITE)
    print(f"face box {np.round(box).astype(int).tolist()}, wrote {args.out}")


if __name__ == "__main__":
    main()
