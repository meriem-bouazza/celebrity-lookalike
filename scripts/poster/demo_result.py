"""Poster figure: a demo result without a gallery photo.

Finds the twin of an example photo the same way the demo does (app/app.py): MTCNN finds and aligns the largest
face, the ready-made model makes the embedding, each gallery person is scored by their best photo (cosine), and
the % uses the demo's look-alike scale (data/gallery/big/pretrained_scale.json). The gallery is the demo's
celebrity gallery (data/gallery/celeb, 119 celebrities). Then it draws the result like the demo's result screen:
the example photo with the face box and the 5 face points (with lines, as in the demo), the % circle, and a
freely licensed photo of the twin with the name. The gallery photo itself is not shown (license), and the
freely licensed photo does not change the %: it is only the picture. The script stops if the twin is not --name.
The photo credits are not in the picture: the poster cites them as references.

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
import app  # noqa: E402  the demo itself, so the twin and the % are computed the same way
from whoisit.data.align import load_image  # noqa: E402
from whoisit.gallery import top_people  # noqa: E402
from whoisit.score_distribution import load_scale, look_alike  # noqa: E402

from pipeline_figure import face_box  # noqa: E402  the MTCNN box, as in pipeline.png
from style import DPI, PLUM, SAGE, TEXT, WHITE, load_fonts  # noqa: E402

FIGURES = Path("docs/poster/figures")
LINE = "#e6dce1"  # border of your photo on the result screen
MUTED = "#6e5563"  # small text on the result screen
WIDTH, HEIGHT = 1860, 650  # px
PHOTO_W, PHOTO_H = 740, 540  # each photo box, px
TOP = 12  # px above the photos
SIDE = 6  # px left and right, so the borders are not cut off
# the 5 points: eyes, nose, mouth corners, and the lines between them, as app.draw_points draws them
POINT_LINES = [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)]


def face(image: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """(Aligned face, 5 face points) of the largest face, as the demo finds it."""
    found = app.detected(image, device)
    if found is None:
        raise SystemExit("No face found in one of the photos.")
    return found


def twin(you: np.ndarray, device: str, gallery_dir: Path, scale_dir: Path) -> dict:
    """Places 1 and 2 of the demo's gallery for your photo: name, cosine of the best photo and the demo's %."""
    load, embed = app.MODELS["pretrained"]
    query = embed(load(device), face(you, device)[0][None], device)[0]
    gallery = np.load(gallery_dir / "pretrained.npz")
    scale = load_scale(scale_dir, "pretrained")
    if scale is None:
        raise SystemExit(f"No look-alike scale in {scale_dir}.")
    places = [{"name": str(name).replace("_", " "), "cosine": round(score, 4), "percent": look_alike(score, scale)}
              for name, score, _ in top_people(query, gallery["embeddings"], gallery["identities"], 2)]
    return {"model": "pretrained", "gallery": str(gallery_dir), "people": len(set(gallery["identities"].tolist())),
            "twin": places[0], "second": places[1], "scale": scale}


def crop(image: np.ndarray, points: np.ndarray, aspect: float) -> tuple[np.ndarray, int, int]:
    """A crop with the photo box's aspect (width / height) around the face, about 6 eye distances high,
    so both faces have about the same size. Returns the crop and its left / top offset in the photo."""
    height, width = image.shape[:2]
    eye = float(np.linalg.norm(points[1] - points[0]))
    h = min(6.0 * eye, height, width / aspect)
    w = h * aspect
    x, y = points.mean(axis=0)
    left = int(round(min(max(x - w / 2, 0), width - w)))
    top = int(round(min(max(y - h * 0.45, 0), height - h)))  # the face a bit above the middle
    return image[top:top + int(h), left:left + int(w)], left, top


def draw(you: np.ndarray, celebrity: np.ndarray, name: str, percent: int, out: Path,
         text_font: str, numbers_font: str, device: str) -> None:
    fig = plt.figure(figsize=(WIDTH / DPI, HEIGHT / DPI), dpi=DPI, facecolor=WHITE)
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_xlim(0, WIDTH)
    canvas.set_ylim(HEIGHT, 0)  # y goes down, like on the screen
    canvas.axis("off")
    aspect = PHOTO_W / PHOTO_H
    boxes = [(SIDE, you, LINE), (WIDTH - SIDE - PHOTO_W, celebrity, SAGE)]
    for n, (left, image, border) in enumerate(boxes):
        points = face(image, device)[1]
        picture, x0, y0 = crop(image, points, aspect)
        canvas.imshow(picture, extent=(left, left + PHOTO_W, TOP + PHOTO_H, TOP), zorder=1)
        canvas.add_patch(Rectangle((left, TOP), PHOTO_W, PHOTO_H, fill=False, edgecolor=border, lw=2.4, zorder=2))
        if n == 0:  # your photo: the face box (as in pipeline.png) and the 5 points with lines (as in the demo)
            scale = PHOTO_W / picture.shape[1]
            box = face_box(image, points, device)
            bx, by = left + (box[[0, 2]] - x0) * scale, TOP + (box[[1, 3]] - y0) * scale
            canvas.add_patch(Rectangle((bx[0], by[0]), bx[1] - bx[0], by[1] - by[0], fill=False, edgecolor=SAGE,
                                       lw=2.4, zorder=3))
            px, py = left + (points[:, 0] - x0) * scale, TOP + (points[:, 1] - y0) * scale
            for a, b in POINT_LINES:
                canvas.plot([px[a], px[b]], [py[a], py[b]], color=app.YOU_COLOR, lw=1.2, zorder=4,
                            solid_capstyle="round")
            canvas.scatter(px, py, s=22, color=app.YOU_COLOR, edgecolors=WHITE, linewidths=1.0, zorder=5)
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
    parser.add_argument("--you", type=Path, default=FIGURES / "example_face.jpg")
    parser.add_argument("--celebrity", type=Path, default=FIGURES / "millie_bobby_brown_wikimedia.jpg",
                        help="a freely licensed photo of the twin, only for the picture")
    parser.add_argument("--name", default="Millie Bobby Brown", help="the expected twin; the script stops if not")
    parser.add_argument("--gallery-dir", type=Path, default=Path("data/gallery/celeb"), help="as --gallery-dir in the demo")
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
    result = twin(you, args.device, args.gallery_dir, args.scale_dir)
    if result["twin"]["name"] != args.name:
        raise SystemExit(f"The twin is {result['twin']['name']}, not {args.name}.")
    draw(you, celebrity, args.name, result["twin"]["percent"], args.out, text_font, numbers_font, args.device)
    numbers = {"you": str(args.you), "celebrity_photo": str(args.celebrity), **result}
    args.out.with_suffix(".json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    first, second = result["twin"], result["second"]
    print(f"twin {first['name']} {first['percent']} % (cosine {first['cosine']}), "
          f"2. {second['name']} {second['percent']} %; wrote {args.out}")


if __name__ == "__main__":
    main()
