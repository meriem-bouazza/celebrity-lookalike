"""Gradio demo: webcam or upload -> align -> embedding -> your celebrity twin and three more look-alikes.

Runs only locally (127.0.0.1, share=False, analytics off) and stores no visitor images:
the uploaded photo is deleted when the next photo comes in, run history in the browser is off,
and Gradio's file cache deletes files older than 5 minutes every 5 minutes. A camera photo goes from the
browser to Python as a data: URI and stays in memory; your photo is shown the same way, so it is never
written to disk. The page has two screens:
1. Start: what the demo does and the webcam preview (it starts when the page opens). "Take a photo" counts
   3 - 2 - 1 on the preview and takes the photo; "or upload a photo" takes a file. Without a face the page stays
   here with a note.
2. Result: your photo and your twin side by side, the same size, with the % circle in its own column between
   them (so it never covers a face); the twin's name and three more look-alikes below. A click on one of them
   puts that person in the twin's place (and the twin into the list). "Try again" goes back to the start with
   the camera ready, a small button switches to our own model and back, and "Show face points" draws the
   5 points MTCNN found (eyes, nose, mouth corners) on your photo and on the look-alikes' photos.
There is no live mode any more: it froze after it found a face, so the KI-Con uses a photo (#120).
One search finds the results of both models, so the model button only changes what is shown.
All visible texts are in TEXT below, in simple German ("de", the default) and simple English ("en"). The switch
"DE | EN" in the header changes them at once on both screens; it keeps the result, the model and the face
points and does not search again (#128).

Usage (the gallery must exist, see README "Run"):
    python app/app.py
    python app/app.py --device cuda
    python app/app.py --gallery-dir data/gallery/celeb --aligned-dir data/aligned/celeb   # celebrity gallery (#71)
The twin is #1 of --gallery-dir and the other look-alikes are its #2 to #4, so the twin always has the highest %
(#120). The big gallery (#83, #87) is not shown any more; --big-gallery-dir only gives the look-alike scale.
"Our model" is shown only when ours.npz exists in every gallery folder the demo uses.
The look-alikes are shown as their original photos (source_path in <aligned-dir>/meta.csv), because the
112 x 112 crops look pixelated; if an original is missing, the crop is shown. The matching uses the crops.
Each look-alike shows a %: 0 % = median score of two strangers, 100 % = 90th percentile of the
scores of two photos of the same person, from <big-gallery-dir>/<model>_scale.json (python -m whoisit.score_distribution,
#103). Both galleries use this one scale per model, so the same gallery photo shows the same %. The score of
a person is always the cosine with their best single photo. Without that file the name shows the raw score.
Then open http://127.0.0.1:7860 in the browser.
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # must be set before gradio is imported

import argparse
import base64
import csv
import html
import random
import re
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

# Every text the visitor sees, in simple German and simple English (#128). {n} is the number of people in a gallery.
# Both languages have the same keys. The internal caption "Ann A · 72 % look-alike" is not shown, so it is not here.
TEXT = {
    "de": {
        "lang_name": "Deutsch",
        "language": "Sprache",
        "title": "Wer ist das?",
        "not_saved": "Dein Foto wird nicht gespeichert",
        # screen 1: start
        "start_label": "KI-Gesichts-Demo",
        "start_heading": "Welchem Promi siehst du ähnlich?",
        "start_line": "Schau in die Kamera. Eine KI vergleicht dein Gesicht mit {n} bekannten Promis und findet "
                      "deinen Zwilling.",
        "many": "vielen",
        "camera": "Kamera-Vorschau",
        "face_guide": "Gesicht hierhin",
        "faces_heading": "Bist du einer von ihnen?",
        "take_photo": "Foto machen",
        "upload": "oder Foto hochladen",
        "no_face": "Kein Gesicht gefunden. Versuch es nochmal mit dem Gesicht in der Mitte.",
        "looking": "Suche deinen Zwilling …",
        "no_camera": "Die Kamera ist nicht bereit. Erlaube die Kamera im Browser oder lade ein Foto hoch.",
        # screen 2: result
        "you": "Du",
        "twin": "Dein Zwilling",
        "models": {"pretrained": "Fertiges Modell", "ours": "Unser Modell"},
        "result_lead": "Du siehst am meisten aus wie",
        "picked_lead": "Du siehst auch aus wie",
        "also": "Sieht auch aus wie · antippen zum Tauschen",
        "twin_source": "unter {n} bekannten Promis",
        "kicker": "Ähnlich",
        "try_again": "Nochmal",
        "to_ours": "Was sagt unser eigenes Modell?",
        "to_pretrained": "Fertiges Modell zeigen",
        "points": "Gesichtspunkte zeigen",
        "scale": "0&nbsp;% = wie zwei Fremde, 100&nbsp;% = wie zwei Fotos derselben Person.",
        "no_photo_error": "Bitte mach zuerst ein Foto oder lade eins hoch.",
        "no_face_error": "Kein Gesicht gefunden. Nimm ein Foto, auf dem dein Gesicht gut zu sehen ist und gerade "
                         "nach vorne schaut.",
    },
    "en": {
        "lang_name": "English",
        "language": "Language",
        "title": "Who is it?",
        "not_saved": "Your photo is not saved",
        # screen 1: start
        "start_label": "Face AI demo",
        "start_heading": "Which celebrity do you look like?",
        "start_line": "Look into the camera. An AI compares your face with {n} well-known celebrities and finds "
                      "your twin.",
        "many": "many",
        "camera": "Camera preview",
        "face_guide": "Put your face here",
        "faces_heading": "Could you be one of them?",
        "take_photo": "Take a photo",
        "upload": "or upload a photo",
        "no_face": "No face found. Try again with your face in the middle.",
        "looking": "Looking for your twin …",
        "no_camera": "The camera is not ready. Allow the camera in the browser, or upload a photo.",
        # screen 2: result
        "you": "You",
        "twin": "Your twin",
        "models": {"pretrained": "Ready-made model", "ours": "Our model"},
        "result_lead": "You look most like",
        "picked_lead": "You also look like",
        "also": "Also looks like · tap to swap",
        "twin_source": "among {n} well-known celebrities",
        "kicker": "Similar",
        "try_again": "Try again",
        "to_ours": "What does our own model say?",
        "to_pretrained": "Show the ready-made model",
        "points": "Show face points",
        "scale": "0&nbsp;% = like two strangers, 100&nbsp;% = like two photos of the same person.",
        "no_photo_error": "Please take a photo or upload one first.",
        "no_face_error": "No face found. Try a photo where your face is clear and looks straight ahead.",
    },
}
LANGUAGES = tuple(TEXT)  # the order of the switch: DE | EN
DEFAULT_LANG = "de"


def number(n: int, lang: str) -> str:
    """1747 -> "1.747" in German, "1,747" in English."""
    text = f"{n:,}"
    return text.replace(",", ".") if lang == "de" else text


# The one setting that switches the model: name -> (load, embed); its gallery is <gallery_dir>/<name>.npz.
MODELS = galleries.MODELS
MODEL_NAMES = ("pretrained", "ours")  # the demo's order; the labels are in TEXT[lang]["models"]
# Colors (#120). Contrast of text on its background (WCAG, at least 4.5:1): text on page 13.4 and on white 14.1,
# muted text on page 6.4 and on white 6.7, white on the button 7.0, % on white 7.0.
PAGE = "#fbf9fa"
WHITE = "#ffffff"
TEXT_COLOR = "#3e2333"
MUTED = "#6e5563"
ACCENT = "#7a4a63"  # main buttons and the % numbers
LINE = "#e6dce1"  # border of the photo areas (decoration)
SAGE = "#98a77a"  # border of the % circle and of the twin photo (decoration)
MODEL_COLORS = {"pretrained": ACCENT, "ours": "#5c6b3c"}  # the look-alikes' face points
YOU_COLOR = TEXT_COLOR  # your face points
UPLOAD_DIR = Path(get_upload_folder())  # where Gradio stores visitor photos; only files here are deleted
# preprocess.py keeps source_path as it got it: relative to the start folder (LFW) or to its --image-root
# (data/celeb_raw for the celebrity photos). The root is not saved, so we try these folders in this order.
ORIGINAL_ROOTS = (Path("."), Path("data/celeb_raw"))
# The % circle has its own column between the two photos (.score-badge), so it never covers a face. On a phone the three are stacked: your photo, the circle, the twin.
# The class names below the "Gradio" line are internals of Gradio 6.30 (pinned in requirements.txt).
# The face guide on the camera is CSS text, so it follows the page's lang attribute (set by the switch).
# !important: Gradio adds a scoped copy of the #camera::after rule below that would win otherwise.
FACE_GUIDES = "\n".join(f'html[lang="{lang}"] #camera::after {{ content: "{TEXT[lang]["face_guide"]}" !important; }}'
                        for lang in LANGUAGES)
CSS = f"""
:root {{ color-scheme: light; }}
body, .gradio-container {{ background: {PAGE} !important; color: {TEXT_COLOR}; }}
.gradio-container {{ width: 100% !important; max-width: 1280px !important; font-family: 'Inter', system-ui, sans-serif; }}
.la-header {{ align-items: center; justify-content: space-between; gap: 16px; border-bottom: 1px solid {LINE};
  padding-bottom: 12px; }}
.la-header > * {{ flex: none !important; width: auto !important; min-width: 0 !important; }}
.header-right {{ align-items: center; gap: 16px !important; flex-wrap: nowrap !important; }}
.header-right > * {{ flex: none !important; width: auto !important; }}  /* no shrinking: the texts would overlap */
.header-right .note {{ white-space: nowrap; }}  /* the privacy line stays on one line next to the switch */
/* the language switch "DE | EN": two small buttons, the chosen one is bold and underlined */
.lang-switch {{ display: flex; align-items: center; gap: 2px; font-size: 15px; color: {MUTED}; }}
.lang-switch button {{ min-width: 44px; min-height: 44px; padding: 0 6px; border: 0; background: transparent;
  font: inherit; font-weight: 600; color: {MUTED}; cursor: pointer; }}
.lang-switch button[aria-pressed="true"] {{ color: {TEXT_COLOR}; font-weight: 700; text-decoration: underline;
  text-underline-offset: 4px; }}
.lang-switch button:hover {{ color: {TEXT_COLOR}; }}
.lang-switch button:focus-visible {{ outline: 2px solid {TEXT_COLOR}; outline-offset: 2px; }}
.brand, .start-heading, .twin-name, .score-circle .pct, .also-item b, .countdown,
.find-button, .pill-button {{ font-family: 'Space Grotesk', sans-serif !important; font-weight: 700 !important; }}
.brand {{ font-size: 30px; line-height: 1.2; color: {TEXT_COLOR}; }}
.note, .lead, .source, .footnote, .figcap {{ font-size: 15px; color: {MUTED}; }}
/* screen 1: one centered column that fits the window without scrolling (1366 x 768 and 1920 x 1080);
   the camera and the photo row are sized with the window height */
.start-screen {{ --cam-h: clamp(200px, calc(73dvh - 235px), 620px); --face: clamp(48px, 8.5dvh, 92px);
  max-width: 1100px; margin: 0 auto !important; width: 100%; align-items: center; text-align: center;
  gap: clamp(8px, 1.6dvh, 18px) !important; padding-top: clamp(8px, 2dvh, 24px); }}
.start-screen > * {{ width: 100%; }}
.start-label {{ margin: 0 0 6px; font-size: 13px; font-weight: 700; letter-spacing: 3px; text-transform: uppercase;
  color: {ACCENT}; }}
.start-heading {{ font-size: clamp(32px, 6dvh, 60px); line-height: 1.05; letter-spacing: -1px; margin: 0 0 8px;
  color: {TEXT_COLOR}; text-wrap: balance; }}
.start-line {{ font-size: clamp(16px, 2.3dvh, 19px); line-height: 1.45; color: {MUTED}; margin: 0 auto;
  max-width: 54em; text-wrap: balance; }}
.start-actions {{ justify-content: center; align-items: center; gap: 24px !important; margin: 0; flex-wrap: wrap; }}
.start-screen .find-button {{ min-height: clamp(52px, 7.5dvh, 64px); }}
#start-note {{ display: flex; justify-content: center; }}
#start-note:empty, #start-note .html-container:has(> .prose:empty) {{ display: none; }}
/* a note ("No face found …") takes the place of the photo row's heading, so the page still fits */
#start-screen:has(.start-note) #faces-heading {{ display: none !important; }}
.start-note {{ margin: 0; padding: 10px 14px; border-left: 4px solid {ACCENT}; background: {WHITE};
  color: {TEXT_COLOR}; font-size: 16px; font-weight: 600; }}
.start-note.looking {{ border-left-color: {SAGE}; font-weight: 500; }}
.nowrap {{ white-space: nowrap; color: inherit !important; font: inherit !important; }}
/* Gradio still draws its timer ("0.0s") when show_progress="hidden"; the note says "Looking for your twin …" */
[data-testid="status-tracker"].hidden {{ display: none !important; }}
/* the webcam preview: the camera image fills the box (cover), rounded, with a sage border and a dashed oval
   as a face guide. Gradio's own capture button is hidden, "Take a photo" takes the photo. */
#camera {{ position: relative; width: min(100%, calc(var(--cam-h) * 16 / 10)) !important; height: auto !important;
  aspect-ratio: 16 / 10; margin: 0 auto !important; padding: 0 !important; overflow: hidden !important;
  border: 3px solid {SAGE} !important; border-radius: 28px !important; background: {TEXT_COLOR} !important;
  box-shadow: none !important; }}
#camera > *, #camera .image-container, #camera .image-frame, #camera .wrap, #camera [data-testid="image"],
#camera .webcam, #camera .video-container {{ width: 100% !important; height: 100% !important; max-height: none !important;
  min-height: 0 !important; margin: 0 !important; }}
#camera video {{ width: 100% !important; height: 100% !important; max-height: none !important; object-fit: cover !important;
  border-radius: 0 !important; }}
#camera .capture-button, #camera .button-wrap, #camera .top-panel {{ display: none !important; }}
#camera::before {{ content: ""; position: absolute; z-index: 5; left: 50%; top: 47%; width: 30%; height: 76%;
  transform: translate(-50%, -50%); border: 3px dashed rgba(255, 255, 255, 0.75); border-radius: 50%;
  pointer-events: none; }}
#camera::after {{ content: "{TEXT[DEFAULT_LANG]["face_guide"]}"; position: absolute; z-index: 5; left: 50%; bottom: 3.5%;
  transform: translateX(-50%); padding: 4px 12px; border-radius: 999px; background: rgba(62, 35, 51, 0.55);
  color: #ffffff; font-size: 14px; white-space: nowrap; pointer-events: none; }}
{FACE_GUIDES}
.countdown {{ position: absolute; inset: 0; z-index: 10; display: flex; align-items: center; justify-content: center;
  font-size: clamp(80px, 18dvh, 160px); color: #FFFFFF; background: rgba(62, 35, 51, 0.25);
  text-shadow: 0 2px 16px rgba(0, 0, 0, 0.5); pointer-events: none; }}
/* screen 1, bottom: 8 random celebrities of the gallery, round, not clickable */
.faces-heading {{ margin: 4px 0 8px; font-size: clamp(15px, 2.1dvh, 18px); font-weight: 600; color: {TEXT_COLOR}; }}
.faces-row {{ display: flex; justify-content: center; flex-wrap: wrap; gap: clamp(8px, 1.4dvh, 16px); margin: 0;
  padding: 0; list-style: none; min-height: var(--face); }}
.faces-row li {{ margin: 0; padding: 0; }}
.faces-row img {{ display: block; width: var(--face); height: var(--face); border-radius: 50%; object-fit: cover;
  border: 2px solid {WHITE}; box-shadow: 0 0 0 1px {LINE}; }}
/* screen 2: the face-off */
.faceoff {{ gap: 16px !important; flex-wrap: nowrap !important; align-items: stretch; padding-top: 24px; }}
.faceoff > .column {{ flex: 1 1 0 !important; min-width: 0 !important; gap: 10px !important; }}
.score-badge {{ flex: 0 0 184px !important; width: 184px !important; min-width: 184px !important;
  align-self: center; display: flex; justify-content: center; }}
.score-circle {{ width: 176px; height: 176px; border-radius: 50%; background: {WHITE}; border: 4px solid {SAGE};
  display: flex; flex-direction: column; align-items: center; justify-content: center; box-sizing: border-box; }}
.score-circle .pct {{ font-size: 56px; line-height: 0.95; color: {ACCENT}; }}
.kicker {{ font-size: 13px; letter-spacing: 2px; text-transform: uppercase; color: {MUTED}; }}
.you-photo {{ display: block; width: 100%; height: 440px; object-fit: contain; background: {WHITE};
  border: 2px solid {LINE}; box-sizing: border-box; }}
.bottom-bar {{ align-items: center; gap: 16px !important; flex-wrap: wrap; padding-top: 24px; }}
/* screen 2: below the face-off */
.result-row {{ border-top: 1px solid {LINE}; padding-top: 24px; margin-top: 16px; gap: 32px !important;
  align-items: flex-start; flex-wrap: wrap; }}
.result-row > * {{ flex: 1 1 420px !important; }}
.twin-name {{ font-size: 64px; line-height: 1; letter-spacing: -1px; margin: 6px 0 4px; color: {TEXT_COLOR};
  text-wrap: balance; overflow-wrap: anywhere; }}
.also-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 10px 0 6px; }}
/* each look-alike is a real button: a click or Enter puts that person in the twin's place */
.also-item {{ display: flex; gap: 10px; align-items: center; min-width: 0; min-height: 44px; padding: 6px;
  font: inherit; text-align: left; color: {TEXT_COLOR}; background: {WHITE}; border: 1px solid {MUTED};
  border-radius: 8px; cursor: pointer; }}  /* border 6.7:1, a control needs 3:1 */
.also-item:hover {{ background: #f3edf0; border-color: {ACCENT}; }}
.also-item:focus-visible {{ outline: 2px solid {TEXT_COLOR}; outline-offset: 2px; }}
.also-item img {{ flex: none; width: 56px; height: 56px; object-fit: cover; }}
.also-item b {{ display: block; font-size: 15px; color: {TEXT_COLOR}; overflow-wrap: anywhere; }}
.also-pct {{ font-family: 'Space Grotesk', sans-serif; font-size: 14px; font-weight: 700;
  font-variant-numeric: tabular-nums; color: {ACCENT}; }}
.footnote {{ margin: 0; }}
/* Gradio */
.gradio-container {{ margin: 0 auto !important; }}
.html-container {{ padding: 0 !important; }}
footer {{ display: none !important; }}
.tile {{ background: {WHITE} !important; border: 2px solid {LINE} !important; border-radius: 0 !important;
  box-shadow: none !important; }}
.tile-twin {{ border-color: {SAGE} !important; }}
.tile, .tile * {{ color: {TEXT_COLOR} !important; }}
.tile .image-frame img, .tile img {{ object-fit: contain; }}
.find-button {{ flex: none !important; width: auto !important; border-radius: 999px !important; min-height: 64px;
  padding: 0 40px !important; font-size: 21px !important; background: {ACCENT} !important; color: #FFFFFF !important; }}
.find-button:hover {{ background: #663d53 !important; }}
.pill-button {{ flex: none !important; width: auto !important; border: 1px solid {ACCENT} !important;
  border-radius: 999px !important; background: {WHITE} !important; color: {ACCENT} !important; min-height: 44px;
  padding: 0 20px !important; font-size: 15px !important; }}
.pill-button:hover {{ background: #f3edf0 !important; }}
.link-button {{ flex: none !important; min-width: 0 !important; width: auto !important; padding: 0 !important;
  border: 0 !important; background: transparent !important; box-shadow: none !important; color: {TEXT_COLOR} !important;
  text-decoration: underline; font-size: 17px !important; font-weight: 400 !important; min-height: 44px; }}
.link-button:hover {{ color: {MUTED} !important; }}
.find-button:focus-visible, .pill-button:focus-visible, .link-button:focus-visible,
.points-toggle input:focus-visible {{ outline: 2px solid {TEXT_COLOR} !important; outline-offset: 2px !important; }}
/* the face points are a small switch (Gradio would center it) */
.points-toggle {{ flex: none !important; width: auto !important; min-width: 0 !important; margin: 0 !important;
  background: transparent !important; border: 0 !important; box-shadow: none !important; }}
.points-toggle label {{ min-height: 44px; display: flex; align-items: center; gap: 8px; font-size: 15px !important;
  color: {MUTED} !important; background: transparent !important; cursor: pointer; }}
.points-toggle input {{ accent-color: {ACCENT}; width: 18px; height: 18px; }}
@media (max-width: 760px) {{
  .la-header {{ flex-wrap: wrap; }}
  .header-right {{ gap: 8px !important; }}
  .header-right {{ flex-wrap: wrap !important; }}
  .header-right > * {{ flex: 0 1 auto !important; min-width: 0 !important; }}
  .header-right .note {{ white-space: normal; }}
  .start-screen {{ --face: 56px; }}
  .start-heading {{ font-size: 34px; }}
  .faces-row {{ display: grid; grid-template-columns: repeat(4, var(--face)); }}
  .faceoff {{ flex-wrap: wrap !important; }}
  .faceoff > .column {{ flex: 1 1 100% !important; }}
  .score-badge {{ flex: 1 1 100% !important; width: 100% !important; min-width: 0 !important; }}
  .score-circle {{ width: 120px; height: 120px; }}
  .score-circle .pct {{ font-size: 38px; }}
  .twin-name {{ font-size: 42px; }}
  .also-grid {{ grid-template-columns: minmax(0, 1fr); }}
}}
"""
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700'
         '&family=Space+Grotesk:wght@700&display=swap">')
THEME = gr.themes.Base(font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    body_background_fill=PAGE, body_text_color=TEXT_COLOR, body_text_color_subdued=MUTED,
    button_primary_background_fill=ACCENT, button_primary_background_fill_hover="#663d53",
    button_primary_text_color="#FFFFFF", checkbox_background_color_selected=ACCENT,
    checkbox_border_color_selected=ACCENT, checkbox_border_color_focus=ACCENT)
# Gradio's own texts (the upload area, the webcam, error titles) follow the browser's language. Gradio has no
# setting for the language, but its i18n setting can give its own keys other texts: here, for every language
# Gradio 6.30 has, the English texts of the keys that can show on this page. Only keys written with a dot
# ("upload_text.drop_image") win over Gradio's own translations; nested dicts do not (checked in Edge in German).
GRADIO_TEXTS = {
    "upload_text.click_to_upload": "Click to Upload", "upload_text.drop_image": "Drop Image Here",
    "upload_text.drop_file": "Drop File Here", "upload_text.paste_clipboard": "Paste from Clipboard",
    "image.allow_webcam_access": "Please allow access to the webcam for recording.", "image.image": "Image",
    "image.drop_to_upload": "Drop an image file here to upload", "image.remove_image": "Remove Image",
    "image_editor.webcam": "Webcam", "image_editor.upload": "Upload", "image_editor.paste": "Paste",
    "common.or": "or", "common.error": "Error", "common.clear": "Clear", "common.remove": "Remove",
    "common.loading": "Loading", "common.download": "Download", "common.undo": "Undo", "common.edit": "Edit",
    "common.record": "Record", "common.stop_recording": "Stop Recording", "common.no_devices": "No devices found",
    "common.progress": "Progress", "file.uploading": "Uploading...",
    "blocks.connection_can_break": "On mobile, the connection can break if this tab is unfocused or the device "
                                   "sleeps, losing your position in queue.",
    "blocks.waiting_for_inputs": "Waiting for file(s) to finish uploading, please retry.",
    "status.queue_position": "In queue: {position} of {size}",
    "audio.record": "Record", "audio.stop": "Stop", "audio.waiting": "Waiting",  # Gradio's webcam buttons
}
GRADIO_LANGUAGES = ("ar", "ca", "ckb", "de", "es", "et", "eu", "fa", "fi", "fr", "he", "hi", "ja", "ko", "lt", "nb",
                    "nl", "pl", "pt-BR", "pt", "ro", "ru", "sv", "ta", "th", "tr", "uk", "ur", "uz", "zh-CN", "zh-TW")
ENGLISH = gr.I18n(**{language: GRADIO_TEXTS for language in GRADIO_LANGUAGES})
# A click (or Enter) on "DE" or "EN" sends the language to Python, like PICK_JS below.
LANG_JS = ("element.addEventListener('click', (event) => {"
           " const button = event.target.closest('button[data-lang]');"
           " if (button) trigger('click', {lang: button.dataset.lang}); });")
# After a switch: the page's lang attribute (screen readers, hyphenation, the face guide), the browser tab's title
# and the camera's hidden label for screen readers. The camera is not an output of the switch: Gradio would draw
# the webcam again and stop it. The language is read from the pressed button of the switch, because a gr.State
# never reaches the browser.
def _js_dict(key):
    return repr({lang: TEXT[lang][key] for lang in LANGUAGES}).replace("'", '"')


SET_PAGE_LANG = ("() => { const lang = document.querySelector('#lang button[aria-pressed=\"true\"]')?.dataset.lang"
                 f" || '{DEFAULT_LANG}'; document.documentElement.lang = lang;"
                 f" document.title = {_js_dict('title')}[lang];"
                 " const label = document.querySelector('#camera [data-testid=\"block-label\"]');"
                 f" if (label) label.textContent = {_js_dict('camera')}[lang]; }}")
# A click (or Enter) on a look-alike's button sends that person's name to Python. The listener sits on the
# component itself, so it still works after the list is drawn again.
PICK_JS = ("element.addEventListener('click', (event) => {"
           " const button = event.target.closest('button[data-name]');"
           " if (button) trigger('click', {name: button.dataset.name}); });")
def no_break(text: str) -> str:
    """Escapes text for HTML and keeps words with a hyphen ("well-known") on one line."""
    return re.sub(r"\w+(?:-\w+)+", lambda word: f'<span class="nowrap">{word[0]}</span>', html.escape(text))


def heading(lead: str, big: str, source: str = "") -> str:
    """The text under the photos: a small line, the big name, and where the twin comes from."""
    line = f'<p class="source">{no_break(source)}</p>' if source else ""
    return f'<span class="lead">{html.escape(lead)}</span><h1 class="twin-name">{html.escape(big)}</h1>{line}'


# Opens the webcam preview: Gradio's webcam shows "Click to Access Webcam" until it has the camera, so this
# clicks it (on page load and after "Try again"). The browser asks for the permission the first time.
OPEN_CAMERA = """async () => {
  const started = Date.now();
  while (Date.now() - started < 15000) {
    const box = document.querySelector('#camera');
    if (box?.querySelector('video')?.srcObject) return;  // the preview runs
    const access = box && [...box.querySelectorAll('button')].find((b) => b.className.split(' ').every(
      (c) => !['upload-container', 'capture-button'].includes(c)));
    if (access) { access.click(); return; }
    await new Promise((done) => setTimeout(done, 200));
  }
}"""
# "Take a photo": counts 3 - 2 - 1 on the preview, then copies the video frame into a JPEG data: URI, mirrored like
# the preview. It goes to Python as the value of a hidden textbox, so it is never uploaded as a file and never
# written to disk. "" if the camera is not running.
TAKE_PHOTO = """async (photo, lang) => {
  const box = document.querySelector('#camera');
  const video = box?.querySelector('video');
  if (!video || !video.videoWidth) return ['', lang];
  const count = document.createElement('div');
  count.className = 'countdown';
  count.setAttribute('aria-live', 'assertive');
  box.appendChild(count);
  for (const n of [3, 2, 1]) {
    count.textContent = n;
    await new Promise((done) => setTimeout(done, 1000));
  }
  count.remove();
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const draw = canvas.getContext('2d');
  draw.translate(canvas.width, 0);
  draw.scale(-1, 1);
  draw.drawImage(video, 0, 0);
  return [canvas.toDataURL('image/jpeg', 0.92), lang];
}"""
# the page is light, also when the system is dark; screen readers read the result out when it comes in
# and the webcam preview opens
ON_LOAD = ("() => { document.body.classList.remove('dark');"
           f" document.documentElement.lang = '{DEFAULT_LANG}';"
           " document.getElementById('title')?.setAttribute('aria-live', 'polite');"
           " (OPEN_CAMERA)(); }").replace("OPEN_CAMERA", OPEN_CAMERA)
# The aligned face of the photo on screen. Its file is kept, because Gradio sends the same path again
# when the button is pressed again; it is deleted as soon as the next photo comes in.
last_face: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}


def detected(photo_path: str | np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(Aligned 112 x 112 face, its 5 landmarks in the photo) of the largest face, or None if there is none.
    A camera photo comes as an RGB array; it is neither kept here nor written to disk."""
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


def your_photo(photo_path: str | np.ndarray, points: bool, device: str = "cpu") -> np.ndarray:
    """Your photo (an uploaded file or a camera photo) as shown next to the twin, with your face points if asked and a face
    was found."""
    image = photo_path if isinstance(photo_path, np.ndarray) else load_image(photo_path)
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
    The look-alike scale is read from scale_dir (default: gallery_dir). match.people is the number of people
    in the gallery, for the text that says where a look-alike comes from."""
    load, embed = MODELS[model_name]
    model = load(device) if model is None else model
    gallery = np.load(gallery_dir / f"{model_name}.npz")
    originals = original_photos(aligned_dir, original_roots)  # only changes the picture, not the matching
    scale = load_scale(scale_dir or gallery_dir, model_name)  # only changes the caption, not the matching

    def match(photo_path: str | None, points: bool = False) -> list[tuple[np.ndarray, str]]:
        if photo_path is None:
            raise gr.Error(TEXT["en"]["no_photo_error"])  # caught by the demo, which shows TEXT[lang]["no_face"]
        face = aligned_face(photo_path, device)
        if face is None:
            raise gr.Error(TEXT["en"]["no_face_error"])
        query = embed(model, face[None], device)[0]
        people = top_people(query, gallery["embeddings"], gallery["identities"], k)
        results = []
        for rank, (name, score, i) in enumerate(people, start=1):
            image, landmarks = show_photo(gallery["image_paths"][i], aligned_dir, originals)
            if points and landmarks is not None:
                image = draw_points(image, landmarks, MODEL_COLORS.get(model_name, YOU_COLOR))
            results.append((image, f"{rank}. {caption(name, score, scale)}"))  # "1. ..." is the best match (#106)
        return results

    match.people = len(set(gallery["identities"].tolist()))
    match.names = sorted(set(gallery["identities"].tolist()))
    portraits = {}

    def portrait(name: str) -> np.ndarray:
        """The person's most typical photo (closest to their mean embedding, so not a photo where the face
        points belong to someone else), cropped around the face. Made once per person."""
        if name not in portraits:
            rows = np.flatnonzero(gallery["identities"] == name)
            vectors = gallery["embeddings"][rows]
            best = rows[int(np.argmax(vectors @ vectors.mean(axis=0)))]
            portraits[name] = portrait_crop(*show_photo(gallery["image_paths"][best], aligned_dir, originals))
        return portraits[name]

    match.portrait = portrait
    return match


def caption(name: str, score: float, scale: dict | None) -> str:
    """Name and the look-alike scale, or the raw score if the gallery has no scale file.
    Only read by split_caption; the visitor sees the name and the % ("Similarity")."""
    name = name.replace("_", " ")
    if scale is None:
        return f"{name} ({score:.2f})"
    return f"{name} · {look_alike(score, scale)} % look-alike"


def face_off(results: list[list[tuple[np.ndarray, str]]], twin_source: str = "", also_source: str = "",
             pick: str | None = None, lang: str = DEFAULT_LANG):
    """(twin photo, % circle html, twin name html, other look-alikes, twin name) from the results of one model's
    rows. The twin is #1 of the last row (the celebrity row, if there are two). With two rows the other look-alikes
    are the first row's best 3 without the twin; with one row they are its #2 and #3.
    pick is the name of a person the visitor clicked in the list: they take the twin's place, and the twin takes
    their place in the list. A name that is not in the list (for example after a model switch) is ignored."""
    twin = results[-1][0]
    name = split_caption(twin[1])[0]
    if len(results) > 1:
        also = [item for item in results[0] if split_caption(item[1])[0] != name][:3]
    else:
        also = results[0][1:]
    lead, source = TEXT[lang]["result_lead"], twin_source
    names = [split_caption(text)[0] for _, text in also]
    if pick in names:
        i = names.index(pick)
        twin, also = also[i], also[:i] + [twin] + also[i + 1:]
        lead, source = TEXT[lang]["picked_lead"], also_source
    name, pct = split_caption(twin[1])
    badge = "" if pct is None else (f'<div class="score-circle"><span class="pct">{pct}&nbsp;%</span>'
                                    f'<span class="kicker">{TEXT[lang]["kicker"]}</span></div>')
    return twin[0], badge, heading(lead, name, source), also, name


def split_caption(text: str) -> tuple[str, str | None]:
    """"1. Ann A · 72 % look-alike" -> ("Ann A", "72"); "1. Ann A (0.41)" -> ("Ann A (0.41)", None)."""
    return re.fullmatch(r"\d+\. (.*?)(?: · (\d+) % look-alike)?", text).groups()


def jpeg_uri(image: np.ndarray) -> str:
    """An RGB image as a data: URI, so it goes to the browser without a file on disk."""
    jpeg = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
    return f"data:image/jpeg;base64,{base64.b64encode(jpeg.tobytes()).decode()}"


def look_alike_list(also: list[tuple[np.ndarray, str]], source: str = "", lang: str = DEFAULT_LANG) -> str:
    """The other look-alikes as buttons with a small photo, name and %, and where they come from ("" if there
    are none). A click on a button puts that person in the twin's place (PICK_JS)."""
    if not also:
        return ""
    items = []
    for image, text in also:
        name, pct = split_caption(text)
        percent = f'<span class="also-pct">{pct}&nbsp;%</span>' if pct else ""
        items.append(f'<button type="button" class="also-item" data-name="{html.escape(name)}">'
                     f'<img alt="" width="56" height="56" src="{jpeg_uri(image)}">'
                     f'<span><b>{html.escape(name)}</b>{percent}</span></button>')
    where = f'<p class="source">{html.escape(source)}</p>' if source else ""
    return f'<span class="lead">{TEXT[lang]["also"]}</span><div class="also-grid">{"".join(items)}</div>{where}'


def you_html(image: np.ndarray, lang: str = DEFAULT_LANG) -> str:
    """Your photo on the result screen, as a data: URI, so it is not written to disk."""
    return f'<img class="you-photo" alt="{TEXT[lang]["you"]}" src="{jpeg_uri(image)}">'


def relabel_you(you_view: str, lang: str) -> str:
    """The same photo with the alt text in another language. The photo is not made again, so a language switch
    does not run the face detection again."""
    return re.sub(r'^<img class="you-photo" alt="[^"]*"', f'<img class="you-photo" alt="{TEXT[lang]["you"]}"',
                  you_view or "")


def source(rows: list[tuple[str, object]], lang: str = DEFAULT_LANG) -> str:
    """Where the twin comes from ("among 119 well-known celebrities"), from the size of the twin's gallery."""
    people = getattr(rows[-1][1], "people", None)
    return TEXT[lang]["twin_source"].format(n=number(people, lang)) if people else ""


def start_html(people: int | None, lang: str = DEFAULT_LANG) -> str:
    """Screen 1, top: the label, the heading and what the demo does. people is the size of the twin's gallery."""
    text = TEXT[lang]
    line = text["start_line"].format(n=number(people, lang) if people else text["many"])
    return (f'<p class="start-label">{text["start_label"]}</p><h1 class="start-heading">{text["start_heading"]}</h1>'
            f'<p class="start-line">{no_break(line)}</p>')


def lang_switch_html(lang: str) -> str:
    """The switch "DE | EN" in the header; the chosen language is pressed. Each button has its own lang, so a
    screen reader says "Deutsch" and "English" right (LANG_JS sends the click)."""
    buttons = [f'<button type="button" data-lang="{code}" lang="{code}" aria-pressed="{str(code == lang).lower()}" '
               f'aria-label="{TEXT[code]["lang_name"]}">{code.upper()}</button>' for code in LANGUAGES]
    return f'<div class="lang-switch" role="group" aria-label="{TEXT[lang]["language"]}">{" | ".join(buttons)}</div>'


def portrait_crop(image: np.ndarray, landmarks: np.ndarray | None, size: int = 184) -> np.ndarray:
    """A square size x size crop around the face (about 4 eye distances wide), for a small round photo.
    Without face points: the middle square of the photo."""
    height, width = image.shape[:2]
    if landmarks is None:
        side, x, y = min(height, width), width / 2, height / 2
    else:
        side = min(4.2 * float(np.linalg.norm(landmarks[1] - landmarks[0])), height, width)
        x, y = landmarks.mean(axis=0)
    left = int(round(min(max(x - side / 2, 0), width - side)))
    top = int(round(min(max(y - side / 2, 0), height - side)))
    side = int(side)
    return cv2.resize(image[top:top + side, left:left + side], (size, size), interpolation=cv2.INTER_AREA)


def faces_html(match, k: int = 8, rng=random) -> str:
    """Screen 1, bottom: k different random people of the gallery as small round photos (new ones on every page
    load), "" if the gallery has no portraits. The photos are not buttons."""
    names = getattr(match, "names", [])
    if not names:
        return ""
    items = "".join(f'<li><img alt="{html.escape(name)}" title="{html.escape(name)}" width="92" height="92" '
                    f'src="{jpeg_uri(match.portrait(name))}"></li>' for name in rng.sample(names, min(k, len(names))))
    return f'<ul class="faces-row" aria-labelledby="faces-title">{items}</ul>'  # the heading's text, in each language


def note_html(text: str) -> str:
    """A note on the start screen, read out by screen readers."""
    return f'<p class="start-note" role="alert">{html.escape(text)}</p>' if text else ""


def looking_html(lang: str = DEFAULT_LANG) -> str:
    """Shown while the photo is searched, in place of Gradio's timer ("0.0s")."""
    return f'<p class="start-note looking" role="status">{html.escape(TEXT[lang]["looking"])}</p>'


def faces_heading_html(lang: str = DEFAULT_LANG) -> str:
    """The heading above the photo row; the row's aria-labelledby points to its id."""
    return f'<h2 class="faces-heading" id="faces-title">{TEXT[lang]["faces_heading"]}</h2>'


def note_for(key: str, lang: str) -> str:
    """The note on the start screen for a key of TEXT ("no_face", "no_camera", "looking"), "" for no note."""
    if not key:
        return ""
    return looking_html(lang) if key == "looking" else note_html(TEXT[lang][key])


def decode_photo(data_uri: str | None) -> np.ndarray | None:
    """The RGB image in a "data:image/jpeg;base64,..." URI from TAKE_PHOTO, or None if there is none."""
    if not data_uri or "," not in data_uri:
        return None
    try:
        data = np.frombuffer(base64.b64decode(data_uri.split(",", 1)[1]), np.uint8)
    except ValueError:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return None if image is None else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Celebrity look-alike demo (local only).")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument("--gallery-dir", type=Path, default=Path("data/gallery"),
                        help="folder with pretrained.npz and ours.npz (default: LFW gallery)")
    parser.add_argument("--aligned-dir", type=Path, default=Path("data/aligned/lfw"),
                        help="aligned photos the gallery was built from")
    parser.add_argument("--big-gallery-dir", type=Path, default=Path("data/gallery/big"),
                        help="big gallery (#83); the demo only reads its look-alike scale (<model>_scale.json)")
    parser.add_argument("--big-aligned-dir", type=Path, default=Path("data/aligned/big"),
                        help="aligned photos the big gallery was built from (not used by the page any more)")
    return parser.parse_args(argv)


def make_rows(args: argparse.Namespace) -> dict[str, list[tuple[str, object]]]:
    """Model name -> [(row label, match)], for every model whose gallery exists in --gallery-dir.
    One row: the twin and the other look-alikes (places 2 to 4) all come from --gallery-dir (the 119
    celebrities), so the twin always has the highest % (#120). The big gallery is not shown any more; its
    folder only gives the look-alike scale. (build_demo and face_off still take two rows: the first row then
    gives the other look-alikes, without the twin.)"""
    rows = [("Your Top 4 Look-Alikes", args.gallery_dir, args.aligned_dir, 4)]
    result = {}
    for name in MODEL_NAMES:
        if all((gallery_dir / f"{name}.npz").exists() for _, gallery_dir, _, _ in rows):
            model = MODELS[name][0](args.device)
            # one scale per model (the big gallery's), so the % values stay as they were
            result[name] = [(label, make_match(name, args.device, gallery_dir, aligned_dir, k, model,
                                               scale_dir=args.big_gallery_dir))
                            for label, gallery_dir, aligned_dir, k in rows]
    return result


def model_button_text(model_name: str, lang: str = DEFAULT_LANG) -> str:
    return TEXT[lang]["to_pretrained"] if model_name == "ours" else TEXT[lang]["to_ours"]


def build_demo(matchers: dict[str, list[tuple[str, object]]], you_photo=your_photo, lang: str = DEFAULT_LANG) -> gr.Blocks:
    """Two screens (start, result), shown and hidden with visible=...
    Only show() draws the twin, the %, the name, the other look-alikes and the caption under the twin, always for
    the model and the language chosen at that moment. Every other event only stores its results (or clears them)
    and then calls show(). show() also clears the result when there is no photo, so a search that ends late cannot
    bring back an old result. lang is the language the page starts in (German; the tests also use English).
    The language switch only changes texts: it never changes the stored result, the photo, the tapped person, the
    model or the face points, so nothing is searched again (#128)."""
    first = next(iter(matchers))
    twin_gallery = matchers[first][-1][1]  # the gallery the twin comes from
    people = getattr(twin_gallery, "people", None)

    def search(photo, points):
        return {name: [match(photo, points=points) for _, match in rows] for name, rows in matchers.items()}

    def screen(name):
        return {start_screen: gr.update(visible=name == "start"), faceoff: gr.update(visible=name == "result"),
                result_screen: gr.update(visible=name == "result")}

    def twin_photo(image, lang):  # the twin's photo with its label (screen readers) in the language
        return gr.update(value=image, label=TEXT[lang]["twin"], alt_text=TEXT[lang]["twin"])

    def show(found, model_name, you, picked, lang):
        if found is None or you is None:  # no result, or no photo any more
            return {twin: twin_photo(None, lang), badge: "", title: "", also_html: "", caption: ""}
        # a person tapped in the list comes from the same gallery as the twin, so the same source text
        where = source(matchers[model_name], lang)
        image, badge_html, title_html, also, name = face_off(found[model_name], where, where, picked, lang)
        return {twin: twin_photo(image, lang), badge: badge_html, title: title_html,
                also_html: look_alike_list(also, lang=lang),
                caption: f'<p class="figcap">{TEXT[lang]["twin"]} · {TEXT[lang]["models"][model_name]}</p>'}

    def note_out(key, lang):  # the note and its key, so a language switch can write it again
        return {note: note_for(key, lang), note_key: key}

    def start_over(lang):  # "Try again": back to screen 1, everything cleared but the language
        return {**screen("start"), state: None, pick: None, you: None, model: first, **note_out("", lang),
                model_button: model_button_text(first, lang), you_view: "", points_box: False}

    def result_for(photo, lang):
        try:
            found = search(photo, False)
        except gr.Error:  # no face: stay on the start screen with a note
            return note_out("no_face", lang)
        return {**start_over(lang), **screen("result"), state: found, you: photo,
                you_view: you_html(you_photo(photo, False), lang)}

    # take_photo and uploaded first show "Looking for your twin …", then the result (Gradio's timer is hidden)
    def take_photo(data_uri, lang):
        photo = decode_photo(data_uri)  # the camera photo stays in memory
        if photo is None:
            yield note_out("no_camera", lang)
            return
        yield note_out("looking", lang)
        yield result_for(photo, lang)

    def uploaded(photo, lang):
        yield note_out("looking", lang)
        yield result_for(photo, lang)

    def redraw(found, photo, points, lang):
        if found is None or photo is None:  # no result: the switch only switches
            return {state: gr.skip()}  # Gradio rejects an empty {}
        return {state: search(photo, points), you_view: you_html(you_photo(photo, points), lang)}

    def switch_model(model_name, lang):
        other = next((name for name in matchers if name != model_name), model_name)
        return {model: other, model_button: model_button_text(other, lang)}

    def texts(lang, model_name, key, view):
        """Every text that does not come from show(), in one language."""
        text = TEXT[lang]
        return {brand: f'<span class="brand">{text["title"]}</span>',
                privacy: f'<span class="note">{text["not_saved"]}</span>', switch: lang_switch_html(lang),
                start_text: start_html(people, lang),
                photo_button: text["take_photo"], upload_button: gr.update(label=text["upload"]),
                **({faces_title: faces_heading_html(lang)} if faces_title is not None else {}),
                **note_out(key, lang), again_button: text["try_again"], model_button: model_button_text(model_name, lang),
                points_box: gr.update(label=text["points"]), footnote: f'<p class="footnote">{text["scale"]}</p>',
                you_view: relabel_you(view, lang)}

    def switch_language(model_name, key, view, evt: gr.EventData):
        chosen = evt._data.get("lang") if isinstance(evt._data, dict) else None
        if chosen not in TEXT:
            return {language: gr.skip()}
        return {language: chosen, **texts(chosen, model_name, key, view)}

    def random_faces():
        return faces_html(twin_gallery)

    def choose(evt: gr.EventData):
        return evt._data.get("name") if isinstance(evt._data, dict) else None

    text = TEXT[lang]
    with gr.Blocks(title=text["title"], delete_cache=(300, 300)) as demo:
        state = gr.State(None)  # model name -> rows of results of the last photo
        pick = gr.State(None)  # the name of the look-alike the visitor clicked, shown in the twin's place
        you = gr.State(None)  # your photo: the upload's file path, or the camera photo (in memory)
        model = gr.State(first)
        language = gr.State(lang)  # "de" or "en"; only the switch changes it, "Try again" keeps it
        note_key = gr.State("")  # the note on the start screen as a TEXT key, so a switch can translate it
        with gr.Row(elem_classes="la-header"):
            brand = gr.HTML(f'<span class="brand">{text["title"]}</span>', elem_id="brand", container=False,
                            padding=False)
            with gr.Row(elem_classes="header-right"):
                privacy = gr.HTML(f'<span class="note">{text["not_saved"]}</span>', elem_id="not-saved",
                                  container=False, padding=False)
                switch = gr.HTML(lang_switch_html(lang), elem_id="lang", container=False, padding=False,
                                 js_on_load=LANG_JS)
        # screen 1: start, one centered column
        with gr.Column(elem_classes="start-screen", elem_id="start-screen") as start_screen:
            start_text = gr.HTML(start_html(people, lang), elem_id="start-text", container=False, padding=False)
            # only the preview: TAKE_PHOTO copies the frame, Gradio's own capture button is hidden
            camera = gr.Image(sources=["webcam"], type="numpy", label=text["camera"], show_label=False,
                              elem_id="camera")
            with gr.Row(elem_classes="start-actions"):
                photo_button = gr.Button(text["take_photo"], variant="primary", elem_id="take-photo",
                                         elem_classes="find-button", scale=0)
                upload_button = gr.UploadButton(text["upload"], file_types=["image"], type="filepath",
                                                elem_id="upload", elem_classes="link-button", scale=0)
            note = gr.HTML("", elem_id="start-note", container=False, padding=False)
            photo_data = gr.Textbox(visible=False)  # filled by TAKE_PHOTO in the browser
            faces_title = None
            if getattr(twin_gallery, "names", None):
                faces_title = gr.HTML(faces_heading_html(lang), elem_id="faces-heading", container=False,
                                      padding=False)
                faces = gr.HTML("", elem_id="faces", container=False, padding=False)
                demo.load(random_faces, None, faces, show_progress="hidden")  # new people on every page load
        # screen 2: result
        with gr.Row(elem_classes="faceoff", elem_id="faceoff", visible=False) as faceoff:
            with gr.Column():
                you_view = gr.HTML("", elem_id="you", container=False, padding=False)
            # its own column between the photos, so the circle never covers a face
            badge = gr.HTML(elem_id="badge", elem_classes="score-badge", container=False, padding=False)
            with gr.Column():
                twin = gr.Image(label=text["twin"], alt_text=text["twin"], show_label=False, interactive=False,
                                container=False, buttons=[], height=440, elem_id="twin", elem_classes=["tile", "tile-twin"])
                caption = gr.HTML("", elem_id="twin-caption", container=False, padding=False)
        with gr.Column(elem_id="result-screen", visible=False) as result_screen:
            with gr.Row(elem_classes="result-row"):
                title = gr.HTML("", elem_id="title", container=False, padding=False)
                also_html = gr.HTML(elem_id="also", container=False, padding=False, js_on_load=PICK_JS)
            with gr.Row(elem_classes="bottom-bar"):
                again_button = gr.Button(text["try_again"], variant="primary", elem_id="try-again",
                                         elem_classes="find-button", scale=0)
                model_button = gr.Button(model_button_text(first, lang), elem_id="model", elem_classes="pill-button",
                                         scale=0, visible=len(matchers) > 1)
                points_box = gr.Checkbox(False, label=text["points"], elem_id="points", elem_classes="points-toggle",
                                         container=False, scale=0, min_width=0)
            footnote = gr.HTML(f'<p class="footnote">{text["scale"]}</p>', elem_id="footnote", container=False,
                               padding=False)
        screens = [start_screen, faceoff, result_screen]
        shown = [twin, badge, title, also_html, caption]
        # show() is quick; Gradio's "processing" text would sit in the % circle
        show_args = dict(fn=show, inputs=[state, model, you, pick, language], outputs=shown, show_progress="hidden")
        everything = screens + [state, pick, you, model, model_button, note, note_key, you_view, points_box]
        # the countdown and the photo happen in the browser (TAKE_PHOTO), then Python gets the photo
        taking = photo_button.click(take_photo, [photo_data, language], everything, js=TAKE_PHOTO,
                                    show_progress="hidden")
        taking.then(**show_args)
        searching = upload_button.upload(uploaded, [upload_button, language], everything, show_progress="hidden")
        searching.then(**show_args)
        again_button.click(start_over, language, everything, cancels=[taking, searching], show_progress="hidden").then(
            **show_args).then(None, js=OPEN_CAMERA).then(None, js=SET_PAGE_LANG)  # Gradio draws the camera's label again
        model_button.click(switch_model, [model, language], [model, model_button], show_progress="hidden").then(
            **show_args)
        also_html.click(choose, None, pick, show_progress="hidden").then(**show_args)
        points_box.input(redraw, [state, you, points_box, language], [state, you_view]).success(**show_args)
        # the language switch: texts only (never state, you, pick, model, the face points' value or the result),
        # then show() draws the result in the new language from the stored result (no new search), then the
        # page's lang attribute and title
        switch_outputs = [language, brand, privacy, switch, start_text, photo_button, upload_button,
                          *([faces_title] if faces_title is not None else []), note, note_key, again_button,
                          model_button, points_box, footnote, you_view]
        switch.click(switch_language, [model, note_key, you_view], switch_outputs, show_progress="hidden").then(
            **show_args).then(None, js=SET_PAGE_LANG)
    return demo


def main() -> None:
    args = parse_args()
    matchers = make_rows(args)
    if "pretrained" not in matchers:  # without it the ready-made model is missing; with no gallery every search fails
        raise SystemExit(f"No gallery found: {args.gallery_dir / 'pretrained.npz'} is missing. Build it first (README \"Run\").")
    demo = build_demo(matchers, you_photo=lambda photo, points: your_photo(photo, points, args.device))
    demo.launch(server_name="127.0.0.1", share=False, run_history=False,  # Gradio would keep every photo in the browser
                css=CSS, theme=THEME, head=FONTS, js=ON_LOAD, i18n=ENGLISH,
                footer_links=[])  # no API link, "built with Gradio" or settings at the bottom


if __name__ == "__main__":
    main()
