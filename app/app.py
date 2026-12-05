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
import base64
import csv
import html
import re
from collections import Counter
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

from gradio.utils import get_upload_folder

from whoisit.data.align import TEMPLATE_112, align_face, detect_largest_face, load_image
from whoisit.data.preprocess import LANDMARK_COLUMNS
from whoisit import gallery as galleries
from whoisit.gallery import top_people
from whoisit.score_distribution import load_scale, look_alike

# The one setting that switches the model: name -> (load, embed); its gallery is <gallery_dir>/<name>.npz.
MODELS = galleries.MODELS
MODEL_LABELS = {"pretrained": "Ready-made model", "ours": "Our model (ArcFace)"}
MODEL_COLORS = {"pretrained": "#2266C4", "ours": "#C2410C"}  # the % and the look-alikes' face points
YOU_COLOR = "#111111"  # your face points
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


def detected(photo_path: str | np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(Aligned 112 x 112 face, its 5 landmarks in the photo) of the largest face, or None if there is none.
    A live camera frame comes as an RGB array; it is neither kept nor written to disk."""
    if isinstance(photo_path, np.ndarray):
        face = detect_largest_face(photo_path, device=device)
        return None if face is None else (align_face(photo_path, face[0]), face[0])
    if photo_path not in last_face:
        for old_path in last_face:
            if Path(old_path).resolve().is_relative_to(UPLOAD_DIR.resolve()):
                Path(old_path).unlink(missing_ok=True)
        last_face.clear()
        image = load_image(photo_path)
        face = detect_largest_face(image, device=device)
        last_face[photo_path] = None if face is None else (align_face(image, face[0]), face[0])
    return last_face[photo_path]


def aligned_face(photo_path: str, device: str) -> np.ndarray | None:
    found = detected(photo_path, device)
    return None if found is None else found[0]


def draw_points(image: np.ndarray, landmarks: np.ndarray, color: str) -> np.ndarray:
    """A copy of image with the 5 face points (eyes, nose, mouth corners) and the lines between them."""
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    marked = image.copy()
    radius = max(2, min(image.shape[:2]) // 80)
    eye_l, eye_r, nose, mouth_l, mouth_r = [tuple(int(round(v)) for v in point) for point in landmarks]
    for a, b in [(eye_l, eye_r), (eye_l, nose), (eye_r, nose), (nose, mouth_l), (nose, mouth_r), (mouth_l, mouth_r)]:
        cv2.line(marked, a, b, rgb, max(1, radius // 2), cv2.LINE_AA)
    for point in (eye_l, eye_r, nose, mouth_l, mouth_r):
        cv2.circle(marked, point, radius + max(1, radius // 2), (255, 255, 255), -1, cv2.LINE_AA)  # white ring
        cv2.circle(marked, point, radius, rgb, -1)
    return marked


def your_photo(photo_path: str, points: bool, device: str = "cpu") -> np.ndarray:
    """Your photo as shown next to the twin, with your face points if asked and a face was found."""
    image = load_image(photo_path)
    found = detected(photo_path, device) if points else None
    return image if found is None else draw_points(image, found[1], YOU_COLOR)


def original_photos(aligned_dir: Path, roots=ORIGINAL_ROOTS) -> dict[str, tuple[Path, np.ndarray | None]]:
    """Aligned image_path -> (its original photo, the 5 landmarks in it or None), for the rows of
    aligned_dir/meta.csv whose original exists."""
    meta = aligned_dir / "meta.csv"
    if not meta.exists():
        return {}
    originals = {}
    with open(meta, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            source = row.get("source_path")
            if not source:
                continue
            values = [row.get(column) for column in LANDMARK_COLUMNS]
            landmarks = np.array(values, dtype=float).reshape(5, 2) if all(values) else None
            for root in roots:
                if (root / source).is_file():  # an absolute source_path stays as it is
                    originals[row["image_path"]] = (root / source, landmarks)
                    break
    return originals


def show_photo(image_path: str, aligned_dir: Path, originals: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """(The original photo of a gallery row, its face points), or the aligned crop with the template's points
    if the original is missing or broken. The points are None if meta.csv has none for the original."""
    if image_path in originals:
        path, landmarks = originals[image_path]
        try:
            return load_image(path), landmarks
        except OSError:  # deleted since the start, or not an image
            pass
    return load_image(aligned_dir / image_path), TEMPLATE_112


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

    def match(photo_path: str | None, points: bool = False) -> list[tuple[np.ndarray, str]]:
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


def face_off(results: list[list[tuple[np.ndarray, str]]], color: str):
    """(twin photo, % circle html, twin name html, other look-alikes) from the results of one model's rows.
    The twin is #1 of the last row (the celebrity row, if there are two); the other look-alikes are the first
    row's top 3 if there are two rows, else its #2 and #3."""
    twin, twin_caption = results[-1][0]
    also = results[0] if len(results) > 1 else results[0][1:]
    name, pct = split_caption(twin_caption)
    badge = "" if pct is None else (f'<div class="score-circle"><span class="pct" style="color: {color}">{pct}&nbsp;%'
                                    '</span><span class="kicker">look-alike</span></div>')
    title = f'<span class="lead">You look most like</span><h1 class="twin-name">{html.escape(name)}</h1>'
    return twin, badge, title, also


def split_caption(text: str) -> tuple[str, str | None]:
    """"1. Ann A · 72 % look-alike" -> ("Ann A", "72"); "1. Ann A (0.41)" -> ("Ann A (0.41)", None)."""
    return re.fullmatch(r"\d+\. (.*?)(?: · (\d+) % look-alike)?", text).groups()


def look_alike_list(also: list[tuple[np.ndarray, str]], color: str) -> str:
    """The other look-alikes as small photos with name and %, as in design A ("" if there are none)."""
    if not also:
        return ""
    items = []
    for image, text in also:
        name, pct = split_caption(text)
        jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        percent = f'<span style="color: {color}">{pct}&nbsp;%</span>' if pct else ""
        items.append(f'<div class="also-item"><img alt="" width="56" height="56" src="data:image/jpeg;base64,'
                     f'{base64.b64encode(jpeg.tobytes()).decode()}"><div><b>{html.escape(name)}</b>{percent}</div></div>')
    return f'<span class="lead">Also looks like</span><div class="also-grid">{"".join(items)}</div>'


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


def twin_caption(model_name: str) -> str:
    return f'<div class="figcap"><span>Your celebrity twin</span><span>{MODEL_LABELS[model_name]}</span></div>'


def build_demo(matchers: dict[str, list[tuple[str, object]]], examples: list[str], you_photo=your_photo) -> gr.Blocks:
    """Design A: the model pill at the top, your photo and your twin side by side with the % between them,
    the twin's name below and the other look-alikes next to it. One search finds the results of every
    model, so the pill only switches what is shown."""

    def find(photo, points, model):
        found = {name: [match(photo, points=points) for _, match in rows] for name, rows in matchers.items()}
        you = you_photo(photo, points)  # after the matching, which found the face or showed the error
        return {state: found, upload: gr.update(visible=False), you_tile: gr.update(value=you, visible=True),
                start: gr.update(visible=False), new_photo_button: gr.update(visible=True), **show(found, model)}

    def show(found, model):
        if found is None:  # no search yet: only the label under the twin changes
            return {caption: twin_caption(model)}
        twin_image, badge_html, title_html, also = face_off(found[model], MODEL_COLORS[model])
        return {caption: twin_caption(model), twin: twin_image, badge: badge_html, title: title_html,
                also_html: look_alike_list(also, MODEL_COLORS[model])}

    def toggle_points(shown):
        shown = not shown
        return shown, gr.update(value="Hide Face Points" if shown else "Show Face Points",
                                variant="primary" if shown else "secondary")

    def redraw(found, photo, points, model):
        if found is None or photo is None:  # no result yet: the button only switches
            return {state: gr.skip()}  # Gradio rejects an empty {}
        return find(photo, points, model)

    def new_photo():
        return {state: None, upload: gr.update(value=None, visible=True), you_tile: gr.update(value=None, visible=False),
                start: gr.update(visible=True), new_photo_button: gr.update(visible=False), twin: None, badge: "",
                title: START_TITLE, also_html: ""}

    def toggle_live(on):
        on = not on
        return {**new_photo(), live_on: on, live_cam: gr.update(value=None, visible=on),
                upload: gr.update(value=None, visible=not on), start: gr.update(visible=not on),
                live_button: gr.update(value="Stop Live Camera" if on else "Live Camera",
                                       variant="primary" if on else "secondary"),
                title: LIVE_TITLE if on else START_TITLE}

    def live(frame, points, model):
        if frame is None:
            return {state: gr.skip()}
        try:
            found = {name: [match(frame, points=points) for _, match in rows] for name, rows in matchers.items()}
        except gr.Error:  # no face in this frame: a hint, and the last result stays
            return {title: NO_FACE_TITLE}
        return {state: found, **show(found, model)}

    first = next(iter(matchers))
    with gr.Blocks(title="Celebrity Look-Alike", delete_cache=(300, 300)) as demo:
        state = gr.State(None)  # model name -> rows of results of the last search
        points = gr.State(False)
        live_on = gr.State(False)
        with gr.Row(elem_classes="la-header"):
            gr.HTML('<span class="brand">Look-Alike</span>', container=False, padding=False)
            model = gr.Radio([(MODEL_LABELS[name], name) for name in matchers], value=first, label="Model", elem_id="model",
                             show_label=False, container=False, elem_classes="model-pill", visible=len(matchers) > 1)
            gr.HTML('<span class="note">Your photo is not saved</span>', container=False, padding=False)
        with gr.Row(elem_classes="toolbar"):
            live_button = gr.Button("Live Camera", variant="secondary", elem_id="live-button",
                                    elem_classes="points-button", scale=0, min_width=200)
            points_button = gr.Button("Show Face Points", variant="secondary", elem_classes="points-button",
                                      scale=0, min_width=200)
        with gr.Row(elem_classes="faceoff"):
            with gr.Column():
                upload = gr.Image(sources=["upload", "webcam"], type="filepath", label="Your photo", show_label=False,
                                  height=440, elem_id="photo", elem_classes="tile")
                # numpy, not filepath: a frame stays in memory and is never written to disk
                live_cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live camera",
                                    show_label=False, height=440, elem_id="live", elem_classes="tile", visible=False)
                you_tile = gr.Image(label="You", alt_text="You", show_label=False, interactive=False, container=False, buttons=[], height=440,
                                    elem_id="you", elem_classes="tile", visible=False)
                with gr.Row(elem_classes="figcap"):
                    gr.HTML("<span>You</span>", container=False, padding=False)
                    new_photo_button = gr.Button("New Photo", elem_id="new-photo", elem_classes="link-button",
                                                 visible=False, scale=0)
                with gr.Column(elem_id="start") as start:
                    find_button = gr.Button("Find My Look-Alikes", variant="primary", elem_classes="find-button")
                    if examples:
                        gr.Examples(examples, inputs=upload)
            badge = gr.HTML(elem_id="badge", elem_classes="score-badge", container=False, padding=False)
            with gr.Column():
                twin = gr.Image(label="Your celebrity twin", alt_text="Your celebrity twin", show_label=False, interactive=False, container=False, buttons=[], height=440,
                                elem_id="twin", elem_classes="tile")
                caption = gr.HTML(twin_caption(first), elem_id="twin-caption", container=False, padding=False)
        with gr.Row(elem_classes="result-row"):
            title = gr.HTML(START_TITLE, elem_id="title", container=False, padding=False)
            also_html = gr.HTML(elem_id="also", container=False, padding=False)
        gr.HTML('<p class="footnote">0&nbsp;% = like two strangers, 100&nbsp;% = like two photos of the same person. '
                'Switch models at the top to see if they agree. Your photo is deleted when the next photo '
                'comes in, at the latest after 10 minutes.</p>', container=False, padding=False)
        results = [state, upload, you_tile, start, new_photo_button, twin, badge, title, also_html, caption]
        find_button.click(find, [upload, points, model], results)
        model.change(show, [state, model], results)
        points_button.click(toggle_points, points, [points, points_button]).then(
            redraw, [state, upload, points, model], results)
        new_photo_button.click(new_photo, None, results)
        live_button.click(toggle_live, live_on, results + [live_on, live_cam, live_button]).then(None, js=START_CAMERA)
        # always_last: a slow laptop skips frames instead of falling behind
        live_cam.stream(live, [live_cam, points, model], results, stream_every=1.5, trigger_mode="always_last",
                        concurrency_limit=1, show_progress="hidden")
    return demo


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
