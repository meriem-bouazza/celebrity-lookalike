"""Poster figure: a demo result without a dataset photo.

Compares your photo with a freely licensed celebrity photo the same way the demo does (app/app.py): MTCNN finds
and aligns the largest face, the ready-made model makes the embeddings, the score is their cosine, and the %
uses the same look-alike scale as the demo (data/gallery/big/pretrained_scale.json). Then it draws the result
like the demo's result screen: your photo, the % circle, and the celebrity photo with the name.
The photo credit is not in the picture: the poster cites it as a reference.

Usage:
    python scripts/poster/demo_result.py --font-dir <folder with Inter and Space Grotesk .ttf files>
Writes docs/poster/figures/demo_result.png (1860 x 650 px, 300 dpi) and demo_result.json (the numbers).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
import app  # noqa: E402  the demo itself, so the % is computed the same way
from whoisit.data.align import load_image  # noqa: E402
from whoisit.score_distribution import load_scale, look_alike  # noqa: E402

from style import DPI, PLUM, SAGE, TEXT, WHITE, load_fonts  # noqa: E402

FIGURES = Path("docs/poster/figures")
LINE = "#e6dce1"  # border of your photo on the result screen
MUTED = "#6e5563"  # small text on the result screen
WIDTH, HEIGHT = 1860, 650  # px
PHOTO_W, PHOTO_H = 740, 540  # each photo box, px
TOP = 12  # px above the photos
SIDE = 6  # px left and right, so the borders are not cut off


def face(image: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """(Aligned face, 5 face points) of the largest face, as the demo finds it."""
    found = app.detected(image, device)
    if found is None:
        raise SystemExit("No face found in one of the photos.")
    return found


def similarity(you: np.ndarray, celebrity: np.ndarray, device: str, scale_dir: Path) -> dict:
    """The cosine of the two embeddings of the ready-made model and the demo's % for it."""
    load, embed = app.MODELS["pretrained"]
    model = load(device)
    embeddings = embed(model, np.stack([face(you, device)[0], face(celebrity, device)[0]]), device)
    score = float(embeddings[0] @ embeddings[1])  # both have norm 1, so this is the cosine
    scale = load_scale(scale_dir, "pretrained")
    if scale is None:
        raise SystemExit(f"No look-alike scale in {scale_dir}.")
    return {"model": "pretrained", "cosine": round(score, 4), "percent": look_alike(score, scale), "scale": scale}


def crop(image: np.ndarray, points: np.ndarray, aspect: float) -> np.ndarray:
    """A crop with the photo box's aspect (width / height) around the face, about 6 eye distances high,
    so both faces have about the same size."""
    height, width = image.shape[:2]
    eye = float(np.linalg.norm(points[1] - points[0]))
    h = min(6.0 * eye, height, width / aspect)
    w = h * aspect
    x, y = points.mean(axis=0)
    left = int(round(min(max(x - w / 2, 0), width - w)))
    top = int(round(min(max(y - h * 0.45, 0), height - h)))  # the face a bit above the middle
    return image[top:top + int(h), left:left + int(w)]


def draw(you: np.ndarray, celebrity: np.ndarray, name: str, percent: int, out: Path,
         text_font: str, numbers_font: str, device: str) -> None:
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=WHITE)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, WIDTH)
    canvas.set_ylim(HEIGHT, 0)  # y goes down, like on the screen
    canvas.axis("off")
    aspect = PHOTO_W / PHOTO_H
    boxes = [(SIDE, you, LINE), (WIDTH - SIDE - PHOTO_W, celebrity, SAGE)]
    for left, image, border in boxes:
        picture = crop(image, face(image, device)[1], aspect)
        canvas.imshow(picture, extent=(left, left + PHOTO_W, TOP + PHOTO_H, TOP), zorder=1)
        canvas.add_patch(Rectangle((left, TOP), PHOTO_W, PHOTO_H, fill=False, edgecolor=border, lw=2.4, zorder=2))
    # the % circle in its own column between the photos, like on the result screen
    cx, cy, r = WIDTH / 2, TOP + PHOTO_H / 2, 155
    canvas.add_patch(Circle((cx, cy), r, facecolor=WHITE, edgecolor=SAGE, lw=3.6, zorder=3))
    canvas.text(cx, cy - 12, f"{percent} %", ha="center", va="center", fontsize=21, color=PLUM,
                fontfamily=numbers_font, fontweight="bold", zorder=4)
    canvas.text(cx, cy + 66, "ÄHNLICH", ha="center", va="center", fontsize=11, color=MUTED, zorder=4,
                fontfamily=text_font)
    # the name under the celebrity photo
    canvas.text(WIDTH - SIDE - PHOTO_W, TOP + PHOTO_H + 10, name, ha="left", va="top", fontsize=17, color=TEXT,
                fontfamily=numbers_font, fontweight="bold")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor=WHITE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--you", type=Path, default=FIGURES / "me.jpg")
    parser.add_argument("--celebrity", type=Path, default=FIGURES / "shakira_wikimedia.jpg")
    parser.add_argument("--name", default="Shakira")
    parser.add_argument("--scale-dir", type=Path, default=Path("data/gallery/big"), help="as --big-gallery-dir in the demo")
    parser.add_argument("--font-dir", type=Path, default=None, help="folder with the Inter and Space Grotesk .ttf files")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, default=FIGURES / "demo_result.png")
    args = parser.parse_args()
    for path in (args.you, args.celebrity):
        if not path.exists():
            raise SystemExit(f"{path} is missing.")
    text_font, numbers_font = load_fonts(args.font_dir)
    you, celebrity = load_image(args.you), load_image(args.celebrity)
    result = similarity(you, celebrity, args.device, args.scale_dir)
    draw(you, celebrity, args.name, result["percent"], args.out, text_font, numbers_font, args.device)
    numbers = {"you": str(args.you), "celebrity": str(args.celebrity), **result}
    args.out.with_suffix(".json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    print(f"cosine {result['cosine']}, {result['percent']} % (scale {args.scale_dir}); wrote {args.out}")


if __name__ == "__main__":
    main()
