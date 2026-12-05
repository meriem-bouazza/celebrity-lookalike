"""Gradio demo: webcam or upload -> align -> embedding -> top-3 look-alikes from the LFW gallery.

Runs only locally (127.0.0.1, share=False, analytics off) and stores no visitor images:
the uploaded photo is deleted when the next photo comes in, run history in the browser is off,
and Gradio's file cache deletes files older than 5 minutes every 5 minutes.
The camera starts only after a click. Each model has its own tab (design A, "face-off"): your photo next to your
celebrity twin with the look-alike % in a circle between them, the twin's name below, then the other look-alikes,
ranked best first ("1. ...", #106). "Show Face Points" draws the 5 points MTCNN found (eyes, nose, mouth corners)
on your photo and on the look-alikes' photos.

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
# Design A ("face-off"): white page, Instrument Serif for the big words, grey photo tiles, black pills.
# The class names below the "Gradio" line are internals of Gradio 6.30 (pinned in requirements.txt).
CSS = """
:root { color-scheme: light; }
.gradio-container { background: #FFFFFF !important; color: #111111; max-width: 1280px !important; }
.la-header { align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 16px; }
.la-header > * { flex: none !important; width: auto !important; min-width: 0 !important; }
.brand { font-family: 'Instrument Serif', serif; font-style: italic; font-size: 34px; line-height: 1.2; }
.note, .figcap, .footnote { font-size: 14px; color: #555555; }
.figcap { display: flex; justify-content: space-between; align-items: center; font-size: 15px; gap: 12px; }
.toolbar { justify-content: flex-end; margin-bottom: -8px; }
.faceoff { position: relative; gap: 16px !important; flex-wrap: nowrap !important; }
.faceoff > .column { min-width: 0 !important; gap: 12px !important; }
.score-badge { position: absolute !important; left: 50%; top: 42%; transform: translate(-50%, -50%); z-index: 10;
  width: auto !important; min-width: 0 !important; flex: none !important; pointer-events: none; }
.score-circle { width: 200px; height: 200px; border-radius: 50%; background: #FFFFFF; border: 1px solid #111111;
  display: flex; flex-direction: column; align-items: center; justify-content: center; }
.score-circle .pct { font-family: 'Instrument Serif', serif; font-size: 84px; line-height: 0.9; }
.kicker { font-size: 13px; letter-spacing: 1px; text-transform: uppercase; color: #555555; }
.result-row { border-top: 1px solid #111111; padding-top: 24px; margin-top: 16px; gap: 32px !important;
  align-items: flex-end; flex-wrap: wrap; }
.result-row > * { flex: 1 1 420px !important; }
.lead { font-size: 14px; color: #555555; }
.twin-name { font-family: 'Instrument Serif', serif; font-weight: 400; font-size: 88px; line-height: 0.95;
  letter-spacing: -1px; margin: 6px 0 0; color: #111111; text-wrap: balance; overflow-wrap: anywhere; }
.also-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 10px; }
.also-item { display: flex; gap: 10px; align-items: center; min-width: 0; }
.also-item img { flex: none; width: 56px; height: 56px; object-fit: cover; background: #EDEDED; }
.also-item b { display: block; font-weight: 600; font-size: 15px; color: #111111; overflow-wrap: anywhere; }
.also-item span { font-size: 14px; font-variant-numeric: tabular-nums; }
/* Gradio */
.gradio-container { margin: 0 auto !important; }
.html-container { padding: 0 !important; }
.tile { background: #EDEDED !important; border: 0 !important; border-radius: 0 !important; box-shadow: none !important; }
.tile .image-frame img, .tile img { object-fit: contain; }
.model-pill { flex: none !important; width: auto !important; border: 1px solid #111111 !important;
  border-radius: 999px !important; padding: 4px !important; background: transparent !important; }
.model-pill .wrap { gap: 0 !important; flex-wrap: nowrap !important; }
.model-pill label { min-height: 44px; padding: 0 22px !important; border: 0 !important; border-radius: 999px !important;
  background: transparent !important; box-shadow: none !important; font-weight: 600; font-size: 15px;
  color: #111111 !important; cursor: pointer; }
.model-pill label.selected { background: #111111 !important; color: #FFFFFF !important; }
.model-pill label.selected * { color: #FFFFFF !important; }
/* hidden, but still reachable with Tab and the arrow keys */
.model-pill input[type=radio] { position: absolute !important; opacity: 0 !important; width: 1px !important;
  height: 1px !important; margin: 0 !important; pointer-events: none; }
.model-pill label:not(.selected):hover, .points-button:not(.primary):hover { background: #F2F2F2 !important; }
.points-button.primary:hover { background: #333333 !important; }
.link-button:hover { color: #555555 !important; }
.model-pill label:focus-within, .points-button:focus-visible, .link-button:focus-visible,
.find-button:focus-visible { outline: 2px solid #111111 !important; outline-offset: 2px !important; }
.points-button { flex: none !important; border: 1px solid #111111 !important; border-radius: 999px !important;
  background: transparent !important; color: #111111 !important; min-height: 44px; padding: 0 20px !important;
  font-weight: 600; font-size: 15px; }
.points-button.primary { background: #111111 !important; color: #FFFFFF !important; }
.link-button { flex: none !important; min-width: 0 !important; width: auto !important; padding: 0 !important;
  border: 0 !important; background: transparent !important; box-shadow: none !important; color: #111111 !important;
  text-decoration: underline; font-size: 15px !important; font-weight: 400 !important; }
.find-button { border-radius: 999px !important; min-height: 48px; font-size: 16px !important; }
@media (max-width: 640px) {
  .score-circle { width: 104px; height: 104px; }
  .score-circle .pct { font-size: 40px; }
  .twin-name { font-size: 48px; }
  .also-grid { grid-template-columns: minmax(0, 1fr); }
}
"""
FONTS = ('<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&display=swap">')
THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    button_primary_background_fill="#111111", button_primary_background_fill_hover="#333333",
    button_primary_text_color="#FFFFFF")
# design A is white, also when the system is dark; screen readers read the result out when it comes in
ON_LOAD = ("() => { document.body.classList.remove('dark');"
           " document.getElementById('title')?.setAttribute('aria-live', 'polite');"
           " document.querySelector('#model')?.setAttribute('aria-label', 'Model'); }")
START_TITLE = '<span class="lead">Upload or take a photo</span><h1 class="twin-name">Who is your twin?</h1>'
LIVE_TITLE = '<span class="lead">Live camera</span><h1 class="twin-name">Look into the camera</h1>'
# Gradio's webcam needs two clicks of its own (access, then record); the Live Camera button does both
# It waits up to a minute, because the record button only comes once the visitor has allowed the camera.
START_CAMERA = """async () => {
  const live = document.querySelector('#live');
  if (!live || !live.offsetParent) return;  // the button just stopped the camera
  const find = (pick) => new Promise((done) => {
    const started = Date.now();
    const timer = setInterval(() => {
      const button = pick();
      if (button || Date.now() - started > 60000) { clearInterval(timer); done(button); }
    }, 100);
  });
  (await find(() => [...live.querySelectorAll('button')].find((b) => b.className.split(' ').every(
    (c) => !['upload-container', 'capture-button'].includes(c)))))?.click();
  (await find(() => live.querySelector('.capture-button')))?.click();
}"""
NO_FACE_TITLE = '<span class="lead">No face found</span><h1 class="twin-name">Look straight into the camera</h1>'
# The aligned face of the photo on screen. Its file is kept, because Gradio sends the same path again
# when the button is pressed again; it is deleted as soon as the next photo comes in.
last_face: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}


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
        results = []
        for rank, (name, score, i) in enumerate(people, start=1):
            image, landmarks = show_photo(gallery["image_paths"][i], aligned_dir, originals)
            if points and landmarks is not None:
                image = draw_points(image, landmarks, MODEL_COLORS.get(model_name, YOU_COLOR))
            results.append((image, f"{rank}. {caption(name, score, scale)}"))  # "1. ..." is the best match (#106)
        return results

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


def main() -> None:
    args = parse_args()
    matchers = make_rows(args)
    if "pretrained" not in matchers:  # without it the ready-made column is missing; with no gallery every search fails
        raise SystemExit(f"No gallery found: {args.gallery_dir / 'pretrained.npz'} is missing. Build it first (README \"Run\").")
    demo = build_demo(matchers, example_photos(), you_photo=lambda photo, points: your_photo(photo, points, args.device))
    demo.launch(server_name="127.0.0.1", share=False, run_history=False,  # Gradio would keep every photo in the browser
                css=CSS, theme=THEME, head=FONTS, js=ON_LOAD)


if __name__ == "__main__":
    main()
