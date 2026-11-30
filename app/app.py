"""Gradio demo: webcam or upload -> align -> embedding -> top-3 look-alikes from the LFW gallery.

Runs only locally (127.0.0.1, share=False, analytics off) and stores no visitor images:
the uploaded photo is deleted when the next photo comes in, run history in the browser is off,
and Gradio's file cache deletes files older than 5 minutes every 5 minutes.
The camera starts only after a click. Both models are shown side by side, each with its look-alikes ranked
best first ("1. ...", #106).

Usage (the gallery must exist, see README "Run"):
    python app/app.py
    python app/app.py --device cuda
    python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb   # celebrity gallery (#71)
If data/gallery/big/pretrained.npz exists (#83), the demo shows two rows: the most similar faces from the big
gallery and the celebrity twin from --gallery-dir (#87). Otherwise one row with the top 3 from --gallery-dir.
"Our model" is shown only when ours.npz exists in every gallery folder the demo uses.
The look-alikes are shown as their original photos (source_path in <aligned-dir>/meta.csv), because the
112 x 112 crops look pixelated; if an original is missing, the crop is shown. The matching uses the crops.
Each look-alike shows "59 % look-alike": 0 % = median score of two strangers, 100 % = 90th percentile of the
scores of two photos of the same person, from <big-gallery-dir>/<model>_scale.json (python -m whoisit.score_distribution,
#103). Both rows use this one scale per model, so the same gallery photo shows the same % in both rows. The score of
a person is always the cosine with their best single photo. Without that file the caption shows the raw score.
Then open http://127.0.0.1:7860 in the browser.
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # must be set before gradio is imported

import argparse
import csv
from collections import Counter
from pathlib import Path

import gradio as gr
import numpy as np

from gradio.utils import get_upload_folder

from whoisit.data.align import detect_and_align, load_image
from whoisit import gallery as galleries
from whoisit.gallery import top_people
from whoisit.score_distribution import load_scale, look_alike

# The one setting that switches the model: name -> (load, embed); its gallery is <gallery_dir>/<name>.npz.
MODELS = galleries.MODELS
MODEL_LABELS = {"pretrained": "Ready-made model", "ours": "Our model (ArcFace)"}
UPLOAD_DIR = Path(get_upload_folder())  # where Gradio stores visitor photos; only files here are deleted
# preprocess.py keeps source_path as it got it: relative to the start folder (LFW) or to its --image-root
# (data/celeb_raw for the celebrity photos). The root is not saved, so we try these folders in this order.
ORIGINAL_ROOTS = (Path("."), Path("data/celeb_raw"))
# Gradio cuts long captions to "1. Lance Arm..." and makes every gallery at least 450 px high, so the two rows
# do not fit on one screen (#106). The class names are internals of Gradio 6.30 (pinned in requirements.txt).
CSS = """
.caption-label { white-space: normal !important; max-width: none !important; left: var(--block-label-margin); }
.grid-wrap.fixed-height { min-height: 0 !important; max-height: none !important; }
"""
# The aligned face of the photo on screen. Its file is kept, because Gradio sends the same path again
# when the button is pressed again; it is deleted as soon as the next photo comes in.
last_face: dict[str, np.ndarray | None] = {}


def aligned_face(photo_path: str, device: str) -> np.ndarray | None:
    if photo_path not in last_face:
        for old_path in last_face:
            if Path(old_path).resolve().is_relative_to(UPLOAD_DIR.resolve()):
                Path(old_path).unlink(missing_ok=True)
        last_face.clear()
        last_face[photo_path] = detect_and_align(load_image(photo_path), device=device)
    return last_face[photo_path]


def original_photos(aligned_dir: Path, roots=ORIGINAL_ROOTS) -> dict[str, Path]:
    """Aligned image_path -> its original photo, for the rows of aligned_dir/meta.csv whose original exists."""
    meta = aligned_dir / "meta.csv"
    if not meta.exists():
        return {}
    originals = {}
    with open(meta, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = row.get("source_path")
            if not source:
                continue
            for root in roots:
                if (root / source).is_file():  # an absolute source_path stays as it is
                    originals[row["image_path"]] = root / source
                    break
    return originals


def show_photo(image_path: str, aligned_dir: Path, originals: dict[str, Path]) -> np.ndarray:
    """The original photo of a gallery row, or its aligned crop if the original is missing or broken."""
    if image_path in originals:
        try:
            return load_image(originals[image_path])
        except OSError:  # deleted since the start, or not an image
            pass
    return load_image(aligned_dir / image_path)


def make_match(model_name: str = "pretrained", device: str = "cpu", gallery_dir: Path = Path("data/gallery"),
               aligned_dir: Path = Path("data/aligned/lfw"), k: int = 3, model=None, original_roots=ORIGINAL_ROOTS,
               scale_dir: Path | None = None):
    """Load the model (unless given) and gallery once and return the function the demo calls for every photo.
    The look-alike scale is read from scale_dir (default: gallery_dir)."""
    load, embed = MODELS[model_name]
    model = load(device) if model is None else model
    gallery = np.load(gallery_dir / f"{model_name}.npz")
    originals = original_photos(aligned_dir, original_roots)  # only changes the picture, not the matching
    scale = load_scale(scale_dir or gallery_dir, model_name)  # only changes the caption, not the matching

    def match(photo_path: str | None) -> list[tuple[np.ndarray, str]]:
        if photo_path is None:
            raise gr.Error("Please take or upload a photo first.")
        face = aligned_face(photo_path, device)
        if face is None:
            raise gr.Error("No face found. Look straight into the camera and try again.")
        query = embed(model, face[None], device)[0]
        people = top_people(query, gallery["embeddings"], gallery["identities"], k)
        return [(show_photo(gallery["image_paths"][i], aligned_dir, originals),
                 f"{rank}. {caption(name, score, scale)}")  # "1. ..." is the best match (#106)
                for rank, (name, score, i) in enumerate(people, start=1)]

    return match


def caption(name: str, score: float, scale: dict | None) -> str:
    """Name and the look-alike scale, or the raw score if the gallery has no scale file."""
    name = name.replace("_", " ")
    if scale is None:
        return f"{name} ({score:.2f})"
    return f"{name} · {look_alike(score, scale)} % look-alike"


def example_photos(metadata: Path = Path("data/lfw_meta.csv"), k: int = 4) -> list[str]:
    """LFW photos of the first k people with only one photo: they are not in the gallery (2+ photos), never CelebA."""
    with open(metadata, newline="") as f:
        rows = list(csv.DictReader(f))
    counts = Counter(row["identity"] for row in rows)
    return [row["image_path"] for row in rows if counts[row["identity"]] == 1 and Path(row["image_path"]).exists()][:k]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Celebrity look-alike demo (local only).")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--gallery-dir", type=Path, default=Path("data/gallery"),
                        help="folder with pretrained.npz and ours.npz (default: LFW gallery)")
    parser.add_argument("--aligned-dir", type=Path, default=Path("data/aligned/lfw"),
                        help="aligned photos the gallery was built from")
    parser.add_argument("--big-gallery-dir", type=Path, default=Path("data/gallery/big"),
                        help="big gallery for the most similar faces (#83); skipped when it has no pretrained.npz")
    parser.add_argument("--big-aligned-dir", type=Path, default=Path("data/aligned/big"),
                        help="aligned photos the big gallery was built from")
    return parser.parse_args(argv)


def make_rows(args: argparse.Namespace) -> dict[str, list[tuple[str, object]]]:
    """Model name -> [(row label, match)], for every model whose gallery exists in all folders shown."""
    if (args.big_gallery_dir / "pretrained.npz").exists():
        rows = [("Most similar faces", args.big_gallery_dir, args.big_aligned_dir, 3),
                ("Your celebrity twin", args.gallery_dir, args.aligned_dir, 1)]
    else:
        rows = [("Your Top 3 Look-Alikes", args.gallery_dir, args.aligned_dir, 3)]
    result = {}
    for name in MODEL_LABELS:
        if all((gallery_dir / f"{name}.npz").exists() for _, gallery_dir, _, _ in rows):
            model = MODELS[name][0](args.device)  # one model for both rows
            # one scale per model for both rows (the big gallery's), so the same photo shows the same %
            result[name] = [(label, make_match(name, args.device, gallery_dir, aligned_dir, k, model,
                                               scale_dir=args.big_gallery_dir))
                            for label, gallery_dir, aligned_dir, k in rows]
    return result


def result_gallery(label: str) -> gr.Gallery:
    """One row of look-alikes. Every row has 3 columns, so the single celebrity twin is as big as one
    of the most similar faces (fit_columns=True would stretch it over the full width, and then a
    portrait photo is cut off at the bottom with its name). "contain" shows the whole photo."""
    return gr.Gallery(label=label, columns=3, fit_columns=False, object_fit="contain")


def build_demo(matchers: dict[str, list[tuple[str, object]]], examples: list[str]) -> gr.Blocks:
    """The photo on the left, next to it one column per model with its ranked look-alikes for every row (#106)."""

    def find(photo):
        results = [match(photo) for rows in matchers.values() for _, match in rows]  # same order as the galleries
        return results[0] if len(results) == 1 else tuple(results)  # Gradio wants a single value for one output

    with gr.Blocks(title="Celebrity Look-Alike", delete_cache=(300, 300)) as demo:
        gr.Markdown("# Celebrity Look-Alike\n0 % = like two random strangers, 100 % = like two very similar photos "
                    "of the same person. Your photo is not saved. It is deleted when the next photo comes in, "
                    "at the latest after 10 minutes.")
        with gr.Row():
            with gr.Column(scale=2):  # narrower than a model, so the look-alikes are big enough on a laptop screen
                photo = gr.Image(sources=["upload", "webcam"], type="filepath", label="Your Photo")
                find_button = gr.Button("Find My Look-Alikes", variant="primary")
                clear_button = gr.ClearButton(photo)
                if examples:
                    gr.Examples(examples, inputs=photo)
            galleries = []
            for name, rows in matchers.items():
                with gr.Column(scale=3):
                    gr.Markdown(f"### {MODEL_LABELS[name]}")
                    galleries += [result_gallery(label) for label, _ in rows]
        clear_button.add(galleries)
        find_button.click(find, photo, galleries)
    return demo


def main() -> None:
    args = parse_args()
    matchers = make_rows(args)
    if "pretrained" not in matchers:  # without it the ready-made column is missing; with no gallery every search fails
        raise SystemExit(f"No gallery found: {args.gallery_dir / 'pretrained.npz'} is missing. Build it first (README \"Run\").")
    demo = build_demo(matchers, example_photos())
    demo.launch(server_name="127.0.0.1", share=False, run_history=False,  # Gradio would keep every photo in the browser
                css=CSS)


if __name__ == "__main__":
    main()
