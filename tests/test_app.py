"""Test for app/app.py, offline (untrained face model, tiny fake gallery)."""

import base64
import json
import re
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app  # noqa: E402

from whoisit import score_distribution  # noqa: E402
from whoisit.data.align import TEMPLATE_112, load_image  # noqa: E402
from whoisit.data.preprocess import LANDMARK_COLUMNS  # noqa: E402
from whoisit.gallery import embed_pretrained, load_pretrained  # noqa: E402


def name_of(caption):
    # "2. Ann A (0.41)" or "2. Ann A · 59 % look-alike" -> "Ann A"
    return re.split(r" \(| · ", caption.split(". ", 1)[1])[0]


def write_gallery(folder, identities=("Ann_A", "Ann_A", "Bob_B", "Cy_C")):
    # by default 4 gallery photos of 3 people; embeddings only need norm 1
    rng = np.random.default_rng(0)
    paths = [f"images/p{i}.jpg" for i in range(len(identities))]
    for path in paths:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / path), rng.integers(0, 256, (112, 112, 3), dtype=np.uint8))
    embeddings = rng.normal(size=(len(identities), 512))
    np.savez(folder / "pretrained.npz", embeddings=embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True),
             identities=np.array(identities), image_paths=np.array(paths))


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setitem(app.MODELS, "pretrained", (lambda device: load_pretrained(device, None), embed_pretrained))


@pytest.fixture
def match(tmp_path, fake_model):
    write_gallery(tmp_path)
    return app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path)


def test_match_returns_three_different_people(match, lfw_people):
    result = match(str(next(iter(lfw_people.values()))[0]))
    captions = [caption for _, caption in result]
    assert len(result) == 3
    assert {name_of(c) for c in captions} == {"Ann A", "Bob B", "Cy C"}
    assert all(image.shape == (112, 112, 3) for image, _ in result)


def test_look_alikes_are_numbered_best_first(match, lfw_people):
    # "1. Ann A (0.41)", "2. ...", "3. ...": rank and score, the best match first (#106)
    captions = [caption for _, caption in match(str(next(iter(lfw_people.values()))[0]))]
    assert [caption.split(". ", 1)[0] for caption in captions] == ["1", "2", "3"]
    scores = [float(caption.rsplit("(", 1)[1].rstrip(")")) for caption in captions]
    assert scores == sorted(scores, reverse=True)


def test_gallery_and_aligned_dir_default_to_lfw():
    args = app.parse_args([])
    assert (args.gallery_dir, args.aligned_dir) == (Path("data/gallery"), Path("data/aligned/lfw"))
    args = app.parse_args(["--gallery-dir", "data/gallery/celeb", "--aligned-dir", "data/aligned/celeb"])
    assert (args.gallery_dir, args.aligned_dir) == (Path("data/gallery/celeb"), Path("data/aligned/celeb"))


def test_big_gallery_defaults():
    args = app.parse_args([])
    assert (args.big_gallery_dir, args.big_aligned_dir) == (Path("data/gallery/big"), Path("data/aligned/big"))


def test_one_row_from_the_celebrity_gallery_even_with_a_big_gallery(tmp_path, fake_model, lfw_people):
    # #120: the twin and the other look-alikes all come from --gallery-dir, so the twin has the highest %
    celeb, big = tmp_path / "celeb", tmp_path / "big"
    write_gallery(celeb, ("Ann_A", "Ann_A", "Bob_B", "Cy_C", "Dee_D", "Eve_E"))
    write_gallery(big)
    args = app.parse_args(["--gallery-dir", str(celeb), "--aligned-dir", str(celeb),
                           "--big-gallery-dir", str(big), "--big-aligned-dir", str(big)])
    rows = app.make_rows(args)
    assert list(rows) == ["pretrained"]
    [(label, match)] = rows["pretrained"]
    assert label == "Your Top 4 Look-Alikes" and match.people == 5
    result = match(str(next(iter(lfw_people.values()))[0]))
    assert len(result) == 4 and len({name_of(c) for _, c in result}) == 4  # places 1 to 4, four people
    scores = [float(c.rsplit("(", 1)[1].rstrip(")")) for _, c in result]
    assert scores == sorted(scores, reverse=True)


def test_one_row_without_big_gallery(tmp_path, fake_model):
    write_gallery(tmp_path)
    args = app.parse_args(["--gallery-dir", str(tmp_path), "--aligned-dir", str(tmp_path),
                           "--big-gallery-dir", str(tmp_path / "missing")])
    rows = app.make_rows(args)
    assert [label for label, _ in rows["pretrained"]] == ["Your Top 4 Look-Alikes"]


def gallery_with_ours(tmp_path, monkeypatch, checkpoint):
    # pretrained.npz and ours.npz exist; our model's loader only records that it was called
    write_gallery(tmp_path)
    (tmp_path / "ours.npz").write_bytes((tmp_path / "pretrained.npz").read_bytes())
    loaded = []
    monkeypatch.setitem(app.MODELS, "ours", (lambda device: loaded.append(device) or load_pretrained(device, None),
                                              embed_pretrained))
    monkeypatch.setattr(app, "OURS_CHECKPOINT", checkpoint)
    args = app.parse_args(["--gallery-dir", str(tmp_path), "--aligned-dir", str(tmp_path),
                           "--big-gallery-dir", str(tmp_path / "missing")])
    return args, loaded


def test_missing_checkpoint_runs_only_the_ready_made_model(tmp_path, fake_model, monkeypatch):
    # a fresh clone: ours.npz is there, but our weights are not in Git -> no crash, only the ready-made model
    args, loaded = gallery_with_ours(tmp_path, monkeypatch, tmp_path / "no_such" / "model.pt")
    rows = app.make_rows(args)
    assert list(rows) == ["pretrained"] and loaded == []
    demo = app.build_demo(rows, you_photo=fake_you)
    assert by_id(demo, "model").visible is False  # no "What does our own model say?"


def test_missing_checkpoint_warns_in_the_terminal(tmp_path, fake_model, monkeypatch, capsys):
    args, _ = gallery_with_ours(tmp_path, monkeypatch, tmp_path / "no_such" / "model.pt")
    app.make_rows(args)
    err = capsys.readouterr().err
    assert "Warning" in err and "model.pt" in err and "ready-made model only" in err


def test_existing_checkpoint_loads_our_model(tmp_path, fake_model, monkeypatch, capsys):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"")  # only its existence counts here; the loader is faked
    args, loaded = gallery_with_ours(tmp_path, monkeypatch, checkpoint)
    rows = app.make_rows(args)
    assert list(rows) == ["pretrained", "ours"] and loaded == ["cpu"]
    assert "Warning" not in capsys.readouterr().err


def test_main_stops_when_gallery_folder_has_no_gallery(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py", "--gallery-dir", str(tmp_path / "celeb")])
    with pytest.raises(SystemExit, match="pretrained.npz"):
        app.main()


def test_match_explains_missing_face(match, tmp_path):
    cv2.imwrite(str(tmp_path / "empty.jpg"), np.zeros((200, 200, 3), dtype=np.uint8))
    with pytest.raises(gr.Error):
        match(str(tmp_path / "empty.jpg"))
    with pytest.raises(gr.Error):
        match(None)


def test_match_deletes_previous_photo_when_next_arrives(match, lfw_people, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(app, "UPLOAD_DIR", upload_dir)
    first, second = upload_dir / "first.jpg", upload_dir / "second.jpg"
    for photo in (first, second):
        photo.write_bytes(Path(next(iter(lfw_people.values()))[0]).read_bytes())
    match(str(first))
    assert first.exists()  # kept while shown, so a model switch can send it again
    assert len(match(str(second))) == 3
    assert not first.exists()
    assert second.exists()


def test_match_keeps_files_outside_upload_folder(match, lfw_people, tmp_path, monkeypatch):
    monkeypatch.setattr(app, "UPLOAD_DIR", tmp_path / "uploads")
    photo = Path(next(iter(lfw_people.values()))[0])
    match(str(photo))
    assert photo.exists()


def test_match_takes_a_live_frame_and_keeps_nothing(match, lfw_people):
    app.last_face.clear()
    frame = app.load_image(next(iter(lfw_people.values()))[0])  # a camera frame comes as an RGB array
    assert len(match(frame)) == 3
    assert app.last_face == {}  # a frame is never kept or written to disk
    with pytest.raises(gr.Error):
        match(np.zeros((200, 200, 3), dtype=np.uint8))


def write_originals(folder):
    # meta.csv like preprocess.py writes it: Ann's originals relative to the start folder (like LFW),
    # Bob's relative to a root (like data/celeb_raw), Cy's original is missing
    originals = {"lfw/Ann_A/a0.jpg": (250, 250), "lfw/Ann_A/a1.jpg": (250, 250), "raw/Bob_B/b.jpg": (300, 200)}
    for path, size in originals.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / path), np.zeros((*size, 3), dtype=np.uint8))
    # only Ann's first photo has its 5 landmarks, as if they were missing for the others
    rows = ["image_path,identity,source_path," + ",".join(LANDMARK_COLUMNS),
            "images/p0.jpg,Ann_A,lfw/Ann_A/a0.jpg,10,20,30,20,20,30,12,40,28,40",
            "images/p1.jpg,Ann_A,lfw/Ann_A/a1.jpg" + "," * 10,
            "images/p2.jpg,Bob_B,Bob_B/b.jpg" + "," * 10,
            "images/p3.jpg,Cy_C,Cy_C/missing.jpg" + "," * 10]
    (folder / "meta.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def original_match(tmp_path, fake_model, monkeypatch):
    write_gallery(tmp_path)
    write_originals(tmp_path)
    monkeypatch.chdir(tmp_path)  # relative source_path is read from the start folder
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    return lambda: {name_of(caption): image.shape for image, caption in
                    app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path,
                                   original_roots=(Path("."), tmp_path / "raw"))("photo.jpg")}


def test_match_shows_original_photo_and_crop_if_missing(original_match):
    shapes = original_match()
    assert shapes == {"Ann A": (250, 250, 3), "Bob B": (300, 200, 3), "Cy C": (112, 112, 3)}


def test_match_shows_crop_if_original_is_broken(original_match, tmp_path):
    (tmp_path / "raw" / "Bob_B" / "b.jpg").write_text("not an image")
    assert original_match()["Bob B"] == (112, 112, 3)


def test_matching_is_the_same_with_originals(original_match, tmp_path):
    # the originals only change the picture: same people, same scores, same order
    model = app.MODELS["pretrained"][0]("cpu")
    with_originals, crops_only = [
        app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path, model=model, original_roots=roots)("photo.jpg")
        for roots in [(Path("."), tmp_path / "raw"), ()]]
    assert [caption for _, caption in with_originals] == [caption for _, caption in crops_only]
    assert {image.shape for image, _ in crops_only} == {(112, 112, 3)}


def write_scale(folder, stranger_median, same_p90, model_name="pretrained"):
    # same_median is in the real files, but the scale does not use it
    scale = {"stranger_median": stranger_median, "same_median": same_p90 - 0.2, "same_p90": same_p90}
    score_distribution.scale_path(folder, model_name).write_text(json.dumps(scale), encoding="utf-8")


def test_scale_caption_keeps_names_and_order(original_match, tmp_path):
    model = app.MODELS["pretrained"][0]("cpu")
    make = lambda: app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path, model=model)("photo.jpg")  # noqa: E731
    raw_only = make()
    assert all(re.fullmatch(r".+ \(-?\d\.\d\d\)", caption) for _, caption in raw_only)  # no scale file: as before

    # a wide scale, so the random fake scores are not all clipped
    write_scale(tmp_path, -1.0, 1.0)
    with_scale = make()
    names = [caption.split(" (")[0] for _, caption in raw_only]
    assert [caption.split(" · ")[0] for _, caption in with_scale] == names
    values = [int(re.fullmatch(r".+ · (\d+) % look-alike", caption).group(1)) for _, caption in with_scale]
    # each value from its raw score, best match first
    scores = [float(caption.rsplit("(", 1)[1].rstrip(")")) for _, caption in raw_only]
    assert values == [pytest.approx((score + 1) / 2 * 100, abs=1) for score in scores]
    assert values == sorted(values, reverse=True)


def test_caption_scale_and_clipping():
    # 100 % at the 90th percentile of the same person, not at its median
    scale = {"stranger_median": 0.1, "same_median": 0.35, "same_p90": 0.6}
    assert app.caption("Ann_A", 0.4, scale) == "Ann A · 60 % look-alike"
    assert app.caption("Ann_A", 0.1, scale) == "Ann A · 0 % look-alike"
    assert app.caption("Ann_A", 0.6, scale) == "Ann A · 100 % look-alike"
    # below the strangers and above the same person: clipped
    assert app.caption("Ann_A", -0.3, scale) == "Ann A · 0 % look-alike"
    assert app.caption("Ann_A", 0.95, scale) == "Ann A · 100 % look-alike"
    assert app.caption("Ann_A", 0.4, None) == "Ann A (0.40)"


def test_old_scale_file_shows_raw_score(original_match, tmp_path):
    # a scale file from before same_p90 counts as missing, instead of an error
    path = score_distribution.scale_path(tmp_path, "pretrained")
    path.write_text(json.dumps({"stranger_median": 0.0, "same_median": 0.5}), encoding="utf-8")
    result = app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path)("photo.jpg")
    assert all("look-alike" not in caption for _, caption in result)


@pytest.fixture
def celeb_and_big(tmp_path, fake_model, monkeypatch):
    # the same 4 gallery photos in both galleries, like Shakira's photos in big and celeb
    celeb, big = tmp_path / "celeb", tmp_path / "big"
    write_gallery(celeb)
    write_gallery(big)
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    args = app.parse_args(["--gallery-dir", str(celeb), "--aligned-dir", str(celeb),
                           "--big-gallery-dir", str(big), "--big-aligned-dir", str(big)])
    return celeb, big, args


def test_the_scale_is_still_the_big_gallerys(celeb_and_big, monkeypatch):
    # the % values do not change: one scale per model, from the big gallery, also though it is not shown
    celeb, big, args = celeb_and_big
    write_scale(big, -1.0, 1.0)
    write_scale(celeb, -0.5, 0.2)  # a celeb scale must not be used
    write_scale(big, 5.0, 6.0, model_name="ours")  # the other model's scale must not be used either
    model = app.MODELS["pretrained"][0]("cpu")  # the fake model is random: use the same one everywhere
    monkeypatch.setitem(app.MODELS, "pretrained", (lambda device: model, embed_pretrained))
    [(_, match)] = app.make_rows(args)["pretrained"]
    on_big_scale = app.make_match(gallery_dir=celeb, aligned_dir=celeb, k=4, model=model, scale_dir=big)
    on_celeb_scale = app.make_match(gallery_dir=celeb, aligned_dir=celeb, k=4, model=model, scale_dir=celeb)
    shown = [caption for _, caption in match("photo.jpg")]
    assert shown == [caption for _, caption in on_big_scale("photo.jpg")]
    assert shown != [caption for _, caption in on_celeb_scale("photo.jpg")]
    assert all(re.fullmatch(r".+ · \d+ % look-alike", c) for c in shown) and not all(c.endswith(" 0 % look-alike") for c in shown)


def test_no_big_scale_shows_raw_score(celeb_and_big):
    celeb, _, args = celeb_and_big
    write_scale(celeb, -1.0, 1.0)  # the celeb scale is not used by the app
    [(_, match)] = app.make_rows(args)["pretrained"]
    assert all("look-alike" not in caption for _, caption in match("photo.jpg"))


def test_one_row_uses_the_big_gallery_scale(tmp_path, fake_model, monkeypatch):
    # without big pretrained.npz, a scale in the big folder is still used
    big = tmp_path / "big"
    big.mkdir()
    write_scale(big, -1.0, 1.0)
    write_gallery(tmp_path)
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    args = app.parse_args(["--gallery-dir", str(tmp_path), "--aligned-dir", str(tmp_path),
                           "--big-gallery-dir", str(big)])
    [(label, match)] = app.make_rows(args)["pretrained"]
    assert label == "Your Top 4 Look-Alikes"
    assert all("look-alike" in caption for _, caption in match("photo.jpg"))


def test_no_meta_csv_means_crops(tmp_path):
    assert app.original_photos(tmp_path) == {}


def fake_matchers(models=("pretrained", "ours"), rows=("Your Top 4 Look-Alikes",)):
    # each match returns 4 people named after its model, so a test sees which part gets which result
    matchers = {name: [(label, lambda photo, points=False, name=name:
                        [(np.zeros((8, 8, 3), np.uint8), f"{i}. {name}/p{i} · {51 - i} % look-alike") for i in range(1, 5)])
                       for label in rows] for name in models}
    for name in models:
        for _, match in matchers[name]:
            match.people = 119
    return matchers


def build(*args, **kwargs):
    """The demo in English: most tests check the English texts (German is the page's default, see the tests
    of the language switch)."""
    return app.build_demo(*args, **{"lang": "en", **kwargs})


def fake_you(photo, points):
    return np.full((8, 8, 3), 255 if points else 0, np.uint8)


FRAME = np.zeros((8, 8, 3), np.uint8)


def events_named(demo, name):
    return [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name]


def event_named(demo, name):
    return events_named(demo, name)[0]


def index_of(demo, event):
    return next(i for i, f in demo.fns.items() if f is event)


def by_id(demo, elem_id):
    [block] = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == elem_id]
    return block


def inputs_of_show(demo):
    """state, model, you, pick: the inputs of show() (its last input is the language)"""
    return event_named(demo, "show").inputs[:4]


def screen_of(demo, out):
    """Which screen an event's output shows: "start" or "result"."""
    visible = {name: out[by_id(demo, elem_id)]["visible"] for name, elem_id in
               [("start", "start-screen"), ("faceoff", "faceoff"), ("result", "result-screen")]}
    [name] = [name for name in ("start", "result") if visible[name]]
    assert visible["faceoff"] is (name == "result")  # the face-off belongs to the result screen
    return name


def found_for(demo, photo="photo.jpg"):
    """The stored results of one upload, as uploaded() puts them into the state."""
    return run(demo, "uploaded", photo)[inputs_of_show(demo)[0]]


def show(demo, found, model="pretrained", you="photo.jpg", picked=None):
    """What show() draws; by default for an uploaded photo."""
    return event_named(demo, "show").fn(found, model, you, picked, "en")


def steps(demo, name, *args):
    """All outputs of a photo event: first "Looking for your twin …", then the result."""
    return list(event_named(demo, name).fn(*args, "en"))


def run(demo, name, *args):
    """The last output of a photo event: the result, or the note."""
    return steps(demo, name, *args)[-1]


def photo_uri(image=None):
    """A camera photo as TAKE_PHOTO sends it: a JPEG data: URI."""
    image = np.full((60, 80, 3), 120, np.uint8) if image is None else image
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image)[1].tobytes()).decode()


def no_face_demo():
    def no_face(photo, points=False):
        raise gr.Error("No face found.")
    return build({"pretrained": [("Your Top 4 Look-Alikes", no_face)]}, you_photo=fake_you)


def test_header_and_start_screen():
    demo = build(fake_matchers(), you_photo=fake_you)
    html_values = [str(b.value) for b in demo.blocks.values() if isinstance(b, gr.HTML)]
    assert demo.title == "Who is it?" and any('class="brand">Who is it?' in v for v in html_values)
    assert any("Your photo is not saved" in v for v in html_values)
    start = by_id(demo, "start-text").value
    assert "Which celebrity do you look like?" in start
    assert 'Look into the camera. An AI compares your face with 119 <span class="nowrap">well-known</span> celebrities and finds your twin.' in start
    assert by_id(demo, "take-photo").value == "Take a photo"
    upload = by_id(demo, "upload")
    assert isinstance(upload, gr.UploadButton) and upload.label == "or upload a photo" and "link-button" in upload.elem_classes
    # the webcam preview on the right; Gradio's own capture button is hidden, "Take a photo" takes the photo
    assert start.startswith('<h1 class="start-heading">')  # no small label above the question (#130)
    camera = by_id(demo, "camera")
    assert isinstance(camera, gr.Image) and camera.sources == ["webcam"] and not camera.streaming
    # one centered column, top to bottom: texts, camera, buttons, note, the three steps (#130)
    screen = by_id(demo, "start-screen")
    assert isinstance(screen, gr.Column)
    order = [getattr(child, "elem_id", None) or getattr(child, "elem_classes", None) for child in screen.children]
    assert [o for o in order if o in ("start-text", "camera", ["start-actions"], "start-note", "guide")] == [
        "start-text", "camera", ["start-actions"], "start-note", "guide"]
    assert by_id(demo, "guide").value == app.guide_html("en")
    ids = {getattr(b, "elem_id", None) for b in demo.blocks.values()}
    assert not ids & {"faces", "faces-heading"}  # the photo row is gone (#130)
    assert by_id(demo, "take-photo").parent is by_id(demo, "upload").parent  # side by side
    assert "(" + app.OPEN_CAMERA + ")()" in app.ON_LOAD  # it opens when the page opens
    assert by_id(demo, "start-screen").visible is True
    assert [by_id(demo, i).visible for i in ("faceoff", "result-screen")] == [False, False]
    assert not any(isinstance(b, (gr.Tab, gr.Gallery, gr.Dataset, gr.Radio)) for b in demo.blocks.values())
    assert demo.delete_cache == (300, 300)  # Gradio's file cache is still emptied every 5 minutes


def test_no_live_mode():
    demo = build(fake_matchers(), you_photo=fake_you)
    ids = {getattr(b, "elem_id", None) for b in demo.blocks.values()}
    assert not ids & {"start-camera", "live", "live-view", "live-bar", "keep", "stop"}
    assert not any(getattr(b, "streaming", False) for b in demo.blocks.values())
    assert not hasattr(app, "START_CAMERA") and not hasattr(app, "live_frame")
    assert not any(key in app.TEXT for key in ("start_camera", "keep", "stop", "live_twin", "face_found"))


def test_result_screen_texts():
    demo = build(fake_matchers(), you_photo=fake_you)
    assert by_id(demo, "try-again").value == "Try again"
    assert by_id(demo, "model").value == "What does our own model say?" and by_id(demo, "model").visible is True
    points = by_id(demo, "points")
    assert isinstance(points, gr.Checkbox) and points.label == "Show face points"
    result = by_id(demo, "result-screen")
    assert points.parent.parent is result and by_id(demo, "model").parent.parent is result  # result screen only
    footnote = [str(b.value) for b in demo.blocks.values() if isinstance(b, gr.HTML) and "footnote" in str(b.value)]
    assert footnote == ['<p class="footnote">0&nbsp;% = like two strangers, 100&nbsp;% = like two photos of the same person.</p>']
    assert by_id(demo, "twin").label == "Your twin" and by_id(demo, "twin").alt_text == "Your twin"


def test_no_examples():
    assert not hasattr(app, "example_photos") and "examples" not in app.TEXT
    assert "examples" not in app.build_demo.__code__.co_varnames


def test_all_visible_texts_are_in_one_english_dict():
    english = app.TEXT["en"]
    for key, text in {"take_photo": "Take a photo", "upload": "or upload a photo", "try_again": "Try again",
                      "to_ours": "What does our own model say?", "to_pretrained": "Show the ready-made model",
                      "no_face": "No face found. Try again with your face in the middle.", "kicker": "Similar",
                      "also": "Also looks like · tap to swap", "result_lead": "You look most like",
                      "twin_source": "among {n} well-known celebrities"}.items():
        assert english[key] == text
    german = re.compile(r"[äöüß]|\b(Foto|Kamera|Zwilling|Gesicht|unter|Neu|Modell)\b")
    assert not [text for text in english.values() if isinstance(text, str) and german.search(text)]


def test_gradio_texts_are_english():
    assert "document.documentElement.lang = 'de'" in app.ON_LOAD  # the page starts in German (#128)
    # Gradio's own texts follow the browser's language; i18n gives them English texts in every language
    translations = app.ENGLISH.translations_dict
    assert set(translations) == set(app.GRADIO_LANGUAGES) and "de" in translations and "en" not in translations
    assert all(texts is app.GRADIO_TEXTS for texts in translations.values())
    assert app.GRADIO_TEXTS["upload_text.drop_image"] == "Drop Image Here" and app.GRADIO_TEXTS["common.error"] == "Error"
    assert app.GRADIO_TEXTS["audio.stop"] == "Stop" and app.GRADIO_TEXTS["audio.record"] == "Record"  # the webcam
    assert all("." in key and isinstance(text, str) for key, text in app.GRADIO_TEXTS.items())  # flat keys only


def test_colors_fonts_and_footer():
    assert (app.PAGE, app.TEXT_COLOR, app.MUTED, app.ACCENT, app.LINE, app.SAGE) == (
        "#fbf9fa", "#3e2333", "#6e5563", "#7a4a63", "#e6dce1", "#98a77a")
    css = app.CSS
    assert "background: #fbf9fa !important" in css
    # photo areas white with a thin border, no big colored areas
    assert re.search(r"\.tile \{ background: #ffffff !important; border: 2px solid #e6dce1", css)
    assert re.search(r"\.you-photo \{[^}]*background: #ffffff;[^}]*border: 2px solid #e6dce1", css)
    assert re.search(r"\.tile-twin \{ border-color: #98a77a", css)  # the twin: 2px sage
    assert re.search(r"\.score-circle \{[^}]*background: #ffffff; border: 4px solid #98a77a", css)
    assert re.search(r"\.score-circle \.pct \{[^}]*color: #7a4a63", css)
    assert re.search(r"\.find-button \{[^}]*background: #7a4a63 !important; color: #FFFFFF", css)
    assert not re.search(r"#cbb9c2|#bcc8a6|#f3f6ef|#f6f2f4", css)  # the old colored areas are gone
    # Space Grotesk for the title, headings, buttons, names and %; Inter for text
    grotesk = css.split("{")[css.split("{").index(next(p for p in css.split("{") if "font-family: 'Space Grotesk'" in p)) - 1]
    for selector in (".brand", ".start-heading", ".twin-name", ".pct", ".also-item b", ".countdown", ".find-button",
                     ".pill-button"):
        assert selector in grotesk
    assert "Space+Grotesk:wght@700" in app.FONTS and "family=Inter" in app.FONTS and "'Inter'" in css
    assert re.search(r"footer \{ display: none !important; \}", css)  # no API link, "built with Gradio", settings


def contrast(a, b):
    def luminance(color):
        c = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    high, low = sorted([luminance(a), luminance(b)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_text_contrast_is_at_least_4_5():
    pairs = [(app.TEXT_COLOR, app.PAGE), (app.TEXT_COLOR, app.WHITE), (app.MUTED, app.PAGE), (app.MUTED, app.WHITE),
             ("#FFFFFF", app.ACCENT), ("#FFFFFF", "#663d53"), (app.ACCENT, app.WHITE), (app.ACCENT, app.PAGE),
             (app.ACCENT, "#f3edf0"), (app.TEXT_COLOR, "#f3edf0")]
    assert all(contrast(text, background) >= 4.5 for text, background in pairs)
    assert contrast(app.MUTED, app.WHITE) >= 3  # the border of the look-alike buttons (a control needs 3:1)


def test_faceoff_photos_are_side_by_side_with_the_circle_in_its_own_column():
    demo = build(fake_matchers(), you_photo=fake_you)
    left, middle, right = by_id(demo, "faceoff").children
    assert isinstance(left, gr.Column) and isinstance(right, gr.Column) and middle is by_id(demo, "badge")
    assert by_id(demo, "you") in left.children
    assert by_id(demo, "twin") in right.children and by_id(demo, "twin-caption") in right.children
    # the same size: both photos use PHOTO_H, and both columns share the width equally
    assert by_id(demo, "twin").height == app.PHOTO_H
    assert re.search(r"\.you-photo \{[^}]*height: " + re.escape(app.PHOTO_H) + ";", app.CSS)
    # the height follows the window (like the start screen), at most 440 px, so the result fits on one screen
    assert app.PHOTO_H == "clamp(160px, calc(100dvh - 510px), 440px)"
    assert re.search(r"\.faceoff > \.column \{ flex: 1 1 0 !important;", app.CSS)
    # the circle is not laid over the photos, so it never covers a face
    badge_css = re.search(r"\.score-badge \{([^}]*)\}", app.CSS).group(1)
    assert "absolute" not in badge_css and "flex: 0 0 184px" in badge_css


def test_one_model_needs_no_model_button():
    demo = build(fake_matchers(models=("pretrained",)), you_photo=fake_you)
    assert by_id(demo, "model").visible is False


def test_take_a_photo_goes_to_the_result():
    demo = build(fake_matchers(), you_photo=fake_you)
    state, model, you, pick = inputs_of_show(demo)
    take = event_named(demo, "take_photo")
    assert (by_id(demo, "take-photo")._id, "click") in [tuple(t) for t in take.targets]
    # the countdown and the photo happen in the browser; the photo comes as a data: URI in a hidden textbox
    assert take.js == app.TAKE_PHOTO and "[3, 2, 1]" in app.TAKE_PHOTO and "toDataURL('image/jpeg'" in app.TAKE_PHOTO
    hidden, language = take.inputs
    assert isinstance(hidden, gr.Textbox) and hidden.visible is False and isinstance(language, gr.State)
    assert "return [canvas.toDataURL('image/jpeg', 0.92), lang];" in app.TAKE_PHOTO  # the language goes along
    out = run(demo, "take_photo", photo_uri())
    assert screen_of(demo, out) == "result" and out[pick] is None and by_id(demo, "start-note") in out
    assert out[by_id(demo, "start-note")] == ""
    assert isinstance(out[you], np.ndarray) and out[you].shape == (60, 80, 3)  # in memory, not a file
    assert set(out[state]) == {"pretrained", "ours"}  # one search, both models
    assert out[by_id(demo, "you")].startswith('<img class="you-photo" alt="You" src="data:image/jpeg;base64,')
    assert any(s.trigger_after == index_of(demo, take) for s in events_named(demo, "show"))
    out = show(demo, out[state], you=out[you])  # show() then draws the result
    assert "pretrained/p1" in out[by_id(demo, "title")] and "50&nbsp;%" in out[by_id(demo, "badge")]


def test_decode_photo():
    image = np.zeros((20, 30, 3), np.uint8)
    image[:, :, 2] = 255  # red in OpenCV's BGR order, so a swap of red and blue would show
    decoded = app.decode_photo(photo_uri(image))
    assert decoded.shape == (20, 30, 3) and decoded[..., 0].mean() > 200 and decoded[..., 2].mean() < 50
    assert app.decode_photo("") is None and app.decode_photo(None) is None
    assert app.decode_photo("data:image/jpeg;base64,bm90IGFuIGltYWdl") is None  # not an image


def test_no_face_stays_on_the_start_screen_with_a_note():
    demo = no_face_demo()
    note = by_id(demo, "start-note")
    for out in (run(demo, "take_photo", photo_uri()), run(demo, "uploaded", "photo.jpg")):
        assert len(out) == 2 and note in out and "no_face" in out.values()  # the note and its key, no screen change
        assert out[note] == ('<p class="start-note" role="alert">'
                             'No face found. Try again with your face in the middle.</p>')


def test_camera_not_ready():
    demo = build(fake_matchers(), you_photo=fake_you)
    out = run(demo, "take_photo", "")  # TAKE_PHOTO sends "" without a running camera
    assert by_id(demo, "start-note") in out and "The camera is not ready" in out[by_id(demo, "start-note")]
    assert len(out) == 2 and "no_camera" in out.values()  # the note and its key


def test_upload_goes_to_the_result():
    demo = build(fake_matchers(), you_photo=fake_you)
    state, model, you, pick = inputs_of_show(demo)
    uploaded = event_named(demo, "uploaded")
    assert (by_id(demo, "upload")._id, "upload") in [tuple(t) for t in uploaded.targets]
    out = run(demo, "uploaded", "photo.jpg")
    assert screen_of(demo, out) == "result" and out[you] == "photo.jpg" and out[pick] is None
    assert out[by_id(demo, "you")].startswith('<img class="you-photo"') and out[by_id(demo, "points")] is False
    assert any(s.trigger_after == index_of(demo, uploaded) for s in events_named(demo, "show"))


def test_try_again_goes_back_to_the_start_with_the_camera_ready():
    demo = build(fake_matchers(), you_photo=fake_you)
    state, model, you, pick = inputs_of_show(demo)
    [again] = events_named(demo, "start_over")
    assert (by_id(demo, "try-again")._id, "click") in [tuple(t) for t in again.targets]
    out = again.fn("en")
    assert screen_of(demo, out) == "start"
    assert (out[state], out[pick], out[you], out[model]) == (None, None, None, "pretrained")
    assert out[by_id(demo, "points")] is False and out[by_id(demo, "start-note")] == ""
    assert out[by_id(demo, "model")] == "What does our own model say?"
    # show() then clears the result, and the page opens the camera again
    show_after = [s for s in events_named(demo, "show") if s.trigger_after == index_of(demo, again)]
    assert show_after
    assert any(f.js == app.OPEN_CAMERA and f.trigger_after == index_of(demo, show_after[0]) for f in demo.fns.values())
    out = show(demo, None, you=None)
    assert out[by_id(demo, "twin")]["value"] is None and out[by_id(demo, "badge")] == "" and out[by_id(demo, "also")] == ""


def test_only_show_draws_the_result():
    # the model button and the caption always show the same model: only show() (also when a live frame calls it)
    # writes the result and the caption, and it runs after every event that changes the stored results
    demo = build(fake_matchers(), you_photo=fake_you)
    result = {by_id(demo, i) for i in ("twin", "badge", "title", "also", "twin-caption")}
    state, model = inputs_of_show(demo)[:2]
    shows = events_named(demo, "show")
    for index, event in demo.fns.items():
        if event in shows or event.fn is None:
            continue
        assert not result & set(event.outputs), event.fn.__name__
        if state in event.outputs or model in event.outputs:
            assert any(s.trigger_after == index for s in shows), event.fn.__name__
    found = found_for(demo)
    for name, label in app.TEXT["en"]["models"].items():
        out = show(demo, found, name)
        assert label in out[by_id(demo, "twin-caption")] and f"{name}/" in out[by_id(demo, "title")]
        assert f"{name}/" in out[by_id(demo, "also")]


def test_model_button_switches_and_back():
    demo = build(fake_matchers(), you_photo=fake_you)
    switch = event_named(demo, "switch_model")
    model = inputs_of_show(demo)[1]
    out = switch.fn("pretrained", "en")
    assert out[model] == "ours" and out[by_id(demo, "model")] == "Show the ready-made model"
    out = switch.fn("ours", "en")
    assert out[model] == "pretrained" and out[by_id(demo, "model")] == "What does our own model say?"
    found = found_for(demo)
    assert "Our model" in show(demo, found, "ours")[by_id(demo, "twin-caption")]
    assert "ours/p1" in show(demo, found, "ours")[by_id(demo, "title")]


def test_empty_input_always_clears_the_result():
    demo = build(fake_matchers(), you_photo=fake_you)
    found = found_for(demo)
    assert "50&nbsp;%" in show(demo, found)[by_id(demo, "badge")]
    out = show(demo, found, you=None)  # a result is stored, but the photo is gone
    assert out[by_id(demo, "twin")]["value"] is None and out[by_id(demo, "badge")] == "" and out[by_id(demo, "title")] == ""


def test_twin_and_look_alikes_come_from_the_same_celebrities():
    # #120: places 2 to 4 of the celebrity gallery, sorted by %, so the twin always has the highest %
    def match(photo, points=False):
        return [(np.zeros((8, 8, 3), np.uint8), f"{i}. {n} · {70 - i} % look-alike")
                for i, n in enumerate(["Ann A", "Bob B", "Cy C", "Dee D"], 1)]
    match.people = 119
    demo = build({"pretrained": [("Your Top 4 Look-Alikes", match)]}, you_photo=fake_you)
    out = show(demo, found_for(demo))
    assert "Ann A" in out[by_id(demo, "title")] and 'among 119 <span class="nowrap">well-known</span> celebrities' in out[by_id(demo, "title")]
    also = out[by_id(demo, "also")]
    assert re.findall(r'data-name="([^"]+)"', also) == ["Bob B", "Cy C", "Dee D"]
    percents = [int(p) for p in re.findall(r"(\d+)&nbsp;%", also)]
    assert percents == sorted(percents, reverse=True) and max(percents) < 69  # the twin (69 %) is the highest
    assert "Also looks like · tap to swap" in also and "among" not in also and "1,747" not in also
    assert "1,747" not in by_id(demo, "start-text").value
    assert '119 <span class="nowrap">well-known</span> celebrities' in by_id(demo, "start-text").value
    assert not any(key in app.TEXT for key in ("also_source", "one_source"))


def pick_demo():
    # two models with different people, so a model switch can be tested
    def row(names):
        def match(photo, points=False):
            return [(np.full((8, 8, 3), i, np.uint8), f"{i}. {n} · {70 - i} % look-alike") for i, n in enumerate(names, 1)]
        match.people = 119
        return match
    rows = {"pretrained": ["Ann A", "Bob B", "Cy C", "Dee D"], "ours": ["Gus G", "Bob B", "Eve E", "Fay F"]}
    return build({name: [("Your Top 4 Look-Alikes", row(names))] for name, names in rows.items()},
                          you_photo=fake_you)


def test_a_tap_on_a_look_alike_swaps_them_with_the_twin():
    demo = pick_demo()
    pick = inputs_of_show(demo)[3]
    choose = event_named(demo, "choose")
    also = by_id(demo, "also")
    assert (also._id, "click") in [tuple(t) for t in choose.targets] and choose.outputs == [pick]
    assert also.js_on_load == app.PICK_JS and "button[data-name]" in app.PICK_JS
    assert any(s.trigger_after == index_of(demo, choose) for s in events_named(demo, "show"))
    picked = choose.fn(gr.EventData(None, {"name": "Cy C"}))
    assert picked == "Cy C"
    found = found_for(demo)
    out = show(demo, found, picked=picked)
    title, listed = out[by_id(demo, "title")], out[by_id(demo, "also")]
    assert "Cy C" in title and "You also look like" in title and 'among 119 <span class="nowrap">well-known</span> celebrities' in title
    assert "67&nbsp;%" in out[by_id(demo, "badge")] and out[by_id(demo, "twin")]["value"].max() == 3  # Cy C's % and photo
    # the old twin takes Cy C's place in the list, so a tap brings them back
    assert re.findall(r'data-name="([^"]+)"', listed) == ["Bob B", "Ann A", "Dee D"]
    out = show(demo, found, picked="Ann A")
    assert "You look most like" in out[by_id(demo, "title")] and 'among 119 <span class="nowrap">well-known</span> celebrities' in out[by_id(demo, "title")]
    # the other model does not have Cy C: it shows its own twin, and the caption its own model
    out = show(demo, found, "ours", picked=picked)
    assert "Gus G" in out[by_id(demo, "title")] and "Our model" in out[by_id(demo, "twin-caption")]
    assert "Bob B" in show(demo, found, "ours", picked="Bob B")[by_id(demo, "title")]  # in both lists: stays
    # a new photo or "Try again" starts with the twin again
    assert run(demo, "uploaded", "photo.jpg")[pick] is None and event_named(demo, "start_over").fn("en")[pick] is None
    assert run(demo, "take_photo", photo_uri())[pick] is None


def test_look_alikes_are_real_buttons():
    image = np.zeros((40, 30, 3), np.uint8)
    out = app.look_alike_list([(image, '2. <i>Bob "B" · 61 % look-alike'), (image, "3. Cy (0.40)")], "among all 9 people")
    assert out.count('<button type="button" class="also-item"') == 2  # Tab, Enter and Space work
    assert 'data-name="&lt;i&gt;Bob &quot;B&quot;"' in out
    assert out.count('src="data:image/jpeg;base64,') == 2 and 'alt=""' in out
    assert "61&nbsp;%" in out and "among all 9 people" in out and "Cy (0.40)" in out
    assert app.look_alike_list([]) == ""
    assert re.search(r"\.also-item:focus-visible \{[^}]*outline", app.CSS)


def test_one_row_shows_number_one_as_twin():
    demo = build(fake_matchers(models=("pretrained",)), you_photo=fake_you)
    out = show(demo, found_for(demo))
    assert "pretrained/p1" in out[by_id(demo, "title")]
    assert re.findall(r'data-name="([^"]+)"', out[by_id(demo, "also")]) == ["pretrained/p2", "pretrained/p3", "pretrained/p4"]


def test_face_points_switch_redraws_on_the_result_screen():
    demo = build(fake_matchers(), you_photo=fake_you)
    box = by_id(demo, "points")
    redraw = event_named(demo, "redraw")
    assert (box._id, "input") in [tuple(t) for t in redraw.targets]  # only a click, not a change from the code
    found = found_for(demo)
    out = redraw.fn(found, "photo.jpg", True, "en")
    you_view = out[by_id(demo, "you")]
    jpeg = np.frombuffer(base64.b64decode(you_view.split("base64,")[1].split('"')[0]), np.uint8)
    assert cv2.imdecode(jpeg, cv2.IMREAD_COLOR).min() > 200  # your photo with points (fake_you: white)
    assert inputs_of_show(demo)[3] not in out  # a tapped look-alike stays in the twin's place
    assert redraw.fn(None, "photo.jpg", True, "en") == {redraw.inputs[0]: gr.skip()}  # no result: only the switch
    assert any(s.trigger_after == index_of(demo, redraw) for s in events_named(demo, "show"))


def test_face_off_one_row_and_two_rows():
    a, b, c, d = (np.full((4, 4, 3), i, np.uint8) for i in range(4))
    top3 = [(a, "1. Ann A · 72 % look-alike"), (b, "2. Bob B · 60 % look-alike"), (c, "3. Cy C · 51 % look-alike")]
    twin, badge, title, also, name = app.face_off([top3], lang="en")
    assert twin is a and "72&nbsp;%" in badge and "Similar" in badge and "Ann A" in title and "<h1" in title
    assert also == top3[1:] and name == "Ann A"
    twin, badge, title, also, name = app.face_off([top3, [(d, "1. Dee D · 64 % look-alike")]],
                                                  "among 119 well-known celebrities")
    assert twin is d and "64&nbsp;%" in badge and "Dee D" in title and also == top3
    assert 'among 119 <span class="nowrap">well-known</span> celebrities' in title
    assert app.face_off([top3, [(d, "1. Bob B · 60 % look-alike")]])[3] == [top3[0], top3[2]]  # twin in the big top 3
    # a picked person swaps places with the twin
    twin, badge, title, also, name = app.face_off([top3, [(d, "1. Dee D · 64 % look-alike")]], "celebs", "all", "Bob B")
    assert twin is b and "60&nbsp;%" in badge and name == "Bob B" and "all" in title
    assert [text for _, text in also] == [top3[0][1], "1. Dee D · 64 % look-alike", top3[2][1]]
    assert app.face_off([top3], pick="Nobody")[0] is a  # a name that is not in the list is ignored


def test_face_off_raw_score_and_escaping():
    image = np.zeros((4, 4, 3), np.uint8)
    _, badge, title, _, _ = app.face_off([[(image, "1. <b>Ann (0.41)")]])
    assert badge == ""  # no scale file: no % circle, the raw score stays in the name
    assert "&lt;b&gt;Ann (0.41)" in title


def test_you_photo_and_note_html():
    assert app.you_html(np.zeros((10, 10, 3), np.uint8), "en").startswith('<img class="you-photo" alt="You" src="data:image/jpeg;base64,')
    assert app.note_html("") == "" and 'role="alert"' in app.note_html("<b>x") and "&lt;b&gt;x" in app.note_html("<b>x")


def test_draw_points_marks_the_five_points_and_keeps_input():
    image = np.zeros((100, 100, 3), np.uint8)
    points = np.array([[30, 40], [70, 40], [50, 55], [35, 75], [65, 75]], dtype=float)
    marked = app.draw_points(image, points, "#2266C4")
    assert image.max() == 0  # the input is not changed
    assert marked.shape == image.shape
    for x, y in points.astype(int):
        assert tuple(marked[y, x]) == (0x22, 0x66, 0xC4)
    assert tuple(marked[3, 3]) == (0, 0, 0)  # far from the face: untouched


def test_photo_points_from_meta_or_template(tmp_path, monkeypatch):
    write_gallery(tmp_path)
    write_originals(tmp_path)
    monkeypatch.chdir(tmp_path)
    originals = app.original_photos(tmp_path, (Path("."), tmp_path / "raw"))
    image, points = app.show_photo("images/p0.jpg", tmp_path, originals)
    assert image.shape == (250, 250, 3)
    assert points.tolist() == [[10, 20], [30, 20], [20, 30], [12, 40], [28, 40]]
    assert app.show_photo("images/p2.jpg", tmp_path, originals)[1] is None  # original without landmarks
    image, points = app.show_photo("images/p3.jpg", tmp_path, originals)  # the crop: points of the template
    assert image.shape == (112, 112, 3) and np.allclose(points, TEMPLATE_112)


def test_match_draws_points_only_when_asked(tmp_path, fake_model, monkeypatch):
    write_gallery(tmp_path)
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    match = app.make_match(gallery_dir=tmp_path, aligned_dir=tmp_path)
    plain, marked = match("photo.jpg"), match("photo.jpg", points=True)
    assert [caption for _, caption in plain] == [caption for _, caption in marked]
    assert all(not np.array_equal(p, m) for (p, _), (m, _) in zip(plain, marked))


def test_your_photo_with_and_without_points(monkeypatch, lfw_people):
    path = str(next(iter(lfw_people.values()))[0])
    plain = load_image(path)
    points = np.array([[90, 100], [150, 100], [120, 130], [95, 160], [145, 160]], dtype=float)
    monkeypatch.setattr(app, "detected", lambda photo, device: (None, points))
    assert np.array_equal(app.your_photo(path, False), plain)
    assert not np.array_equal(app.your_photo(path, True), plain)
    monkeypatch.setattr(app, "detected", lambda photo, device: None)  # no face: the photo without points
    assert np.array_equal(app.your_photo(path, True), plain)
    # a live camera frame comes as an array
    monkeypatch.setattr(app, "detected", lambda photo, device: (None, points))
    assert not np.array_equal(app.your_photo(plain, True), plain) and app.your_photo(plain, True).shape == plain.shape


def test_looking_for_your_twin_instead_of_gradios_timer():
    demo = build(fake_matchers(), you_photo=fake_you)
    note = by_id(demo, "start-note")
    assert '[data-testid="status-tracker"].hidden { display: none !important; }' in app.CSS  # no "0.0s"
    for name, arg in (("take_photo", photo_uri()), ("uploaded", "photo.jpg")):
        assert event_named(demo, name).show_progress == "hidden"
        first, result = steps(demo, name, arg)
        assert first[note] == '<p class="start-note looking" role="status">Looking for your twin …</p>'
        assert "looking" in first.values() and len(first) == 2  # the note and its key
        assert screen_of(demo, result) == "result" and result[note] == ""  # the note goes away with the result
    assert steps(demo, "take_photo", "")[0][note].startswith('<p class="start-note" role="alert">The camera')
    demo = no_face_demo()
    note = by_id(demo, "start-note")
    first, result = steps(demo, "uploaded", "photo.jpg")  # no face: the note replaces "Looking …"
    assert "Looking for your twin" in first[note] and "No face found" in result[note]


def test_well_known_does_not_break_at_the_hyphen():
    assert ".nowrap { white-space: nowrap; color: inherit !important; font: inherit !important; }" in app.CSS
    assert app.no_break("119 well-known <b>") == '119 <span class="nowrap">well-known</span> &lt;b&gt;'
    assert app.start_html(119, "en").count('class="nowrap"') == 1
    assert '<span class="nowrap">well-known</span>' in app.heading("You look most like", "Ann-Marie A", "among 119 well-known celebrities")
    assert "Ann-Marie A</h1>" in app.heading("x", "Ann-Marie A")  # the name itself is unchanged


def test_start_screen_is_one_centered_column_that_fits_the_window():
    css = app.CSS
    start = re.search(r"\.start-screen \{([^}]*)\}", css).group(1)
    assert "max-width: 1100px" in start and "text-align: center" in start
    # the camera gets all the height the rest does not need, so the page fits without scrolling (#130)
    assert "--cam-h: clamp(200px, calc(86dvh - 224px), 1000px)" in start
    # the column fills the window below the header, and its content is centered in it
    assert "min-height: calc(100dvh - 109px)" in start and "justify-content: center" in start
    assert "padding-top" not in start  # the space above and below is the same
    assert ".start-label" not in css and ".faces-row" not in css and "--face" not in css
    assert re.search(r"\.start-actions \{ justify-content: center", css)
    assert "#start-screen:has(.start-note) #guide { display: none !important; }" in css  # a note takes its place
    assert ".gradio-container { width: 100% !important; max-width: 1280px" in css
    phone = css[css.index("@media (max-width: 760px)"):]
    assert ".steps { flex-direction: column;" in phone  # on a phone: the steps are stacked


def test_camera_preview_fills_a_rounded_box_with_a_face_guide():
    css = app.CSS
    camera = re.search(r"#camera \{([^}]*)\}", css).group(1)
    assert "border: 3px solid #98a77a !important" in camera and "border-radius: 28px !important" in camera
    assert "overflow: hidden !important" in camera and "aspect-ratio: 16 / 10" in camera
    assert "width: min(100%, calc(var(--cam-h) * 16 / 10))" in camera
    assert re.search(r"#camera video \{[^}]*object-fit: cover !important", css)  # no white bars
    oval = re.search(r"#camera::before \{([^}]*)\}", css).group(1)
    assert "border: 3px dashed rgba(255, 255, 255, 0.75)" in oval and "border-radius: 50%" in oval
    assert "pointer-events: none" in oval
    # 70 % of the preview height, shaped like a face (width 0.75 of the height), centered (#130)
    assert "left: 50%; top: 50%; height: 70%; width: auto;" in oval and "aspect-ratio: 3 / 4" in oval
    assert "transform: translate(-50%, -50%)" in oval
    # the label sits in the middle of the free space above the oval (the top 15 %), a bit bigger
    guide = re.search(r"#camera::after \{([^}]*)\}", css).group(1)
    assert "top: 7.5%" in guide and "bottom" not in guide and "transform: translate(-50%, -50%)" in guide
    assert "font-size: 18px" in guide and "background: rgba(62, 35, 51, 0.55)" in guide
    assert re.search(r'#camera::after \{ content: "Gesicht hierhin";', css)  # German is the default
    assert 'html[lang="en"] #camera::after { content: "Put your face here" !important; }' in css
    assert "#camera .capture-button, #camera .button-wrap, #camera .top-panel { display: none !important; }" in css
    assert ".countdown { position: absolute; inset: 0; z-index: 10;" in css  # above the oval (z-index 5)
    assert "tile" not in (by_id(build(fake_matchers(), you_photo=fake_you), "camera").elem_classes or [])


def test_guide_has_three_quiet_steps_with_icons():
    for lang, texts in {"de": ["Foto machen", "Promi-Zwilling sehen und auswählen", "Selfie mit deinem Promi machen"],
                        "en": ["Take a photo", "See your celebrity twin and pick one",
                               "Take a selfie with your celebrity"]}.items():
        guide = app.guide_html(lang)
        assert [app.TEXT[lang][f"step_{i}"] for i in (1, 2, 3)] == texts
        assert guide.startswith(f'<ol class="steps" aria-label="{app.TEXT[lang]["steps_label"]}">')
        items = re.findall(r"<li>(.*?)</li>", guide)
        assert len(items) == 3
        for i, (item, text) in enumerate(zip(items, texts), start=1):
            assert item.startswith("<svg") and 'aria-hidden="true"' in item and 'stroke="currentColor"' in item
            assert item.endswith(f'<span class="step-number">{i}</span><span>{text}</span>')
        assert "<button" not in guide and "<a " not in guide and "onclick" not in guide  # not clickable
    assert app.TEXT["de"]["steps_label"] == "So geht's" and app.TEXT["en"]["steps_label"] == "How it works"
    css = app.CSS
    steps = re.search(r"\.steps \{([^}]*)\}", css).group(1)
    assert "display: flex" in steps and "list-style: none" in steps  # one row on a computer
    item = re.search(r"\.steps li \{([^}]*)\}", css).group(1)
    assert "font-size: 18px" in item and "color: #6e5563" in item  # quiet: the muted text color
    assert re.search(r"\.step-number \{[^}]*color: #7a4a63", css)


def test_header_title_is_small_so_the_question_is_the_only_big_heading():
    assert re.search(r"\.brand \{ font-size: 22px;", app.CSS)


# --- language switch (#128) ---

def switch_to(demo, lang, model="pretrained", key="", view=""):
    """What the switch "DE | EN" sends back when the visitor clicks lang."""
    return event_named(demo, "switch_language").fn(model, key, view, gr.EventData(None, {"lang": lang}))


def test_every_text_exists_in_both_languages():
    assert app.LANGUAGES == ("de", "en") and app.DEFAULT_LANG == "de"
    german, english = app.TEXT["de"], app.TEXT["en"]
    assert german.keys() == english.keys() and german["models"].keys() == english["models"].keys()
    for key in english:
        if isinstance(english[key], str):
            assert german[key] and re.findall(r"{\w*}", german[key]) == re.findall(r"{\w*}", english[key]), key
            assert ("&nbsp;" in german[key]) == ("&nbsp;" in english[key]), key
    # the German texts from the issue, in simple German
    for key, text in {"title": "Wer ist das?",
                      "start_heading": "Welchem Promi siehst du ähnlich?", "take_photo": "Foto machen",
                      "upload": "oder Foto hochladen", "face_guide": "Gesicht hierhin",
                      "step_1": "Foto machen", "step_2": "Promi-Zwilling sehen und auswählen",
                      "step_3": "Selfie mit deinem Promi machen", "you": "Du", "twin": "Dein Zwilling",
                      "result_lead": "Du siehst am meisten aus wie",
                      "also": "Sieht auch aus wie · antippen zum Tauschen", "twin_source": "unter {n} bekannten Promis",
                      "kicker": "Ähnlich", "try_again": "Nochmal", "to_ours": "Was sagt unser eigenes Modell?",
                      "to_pretrained": "Fertiges Modell zeigen", "points": "Gesichtspunkte zeigen",
                      "looking": "Suche deinen Zwilling …", "not_saved": "Dein Foto wird nicht gespeichert",
                      "no_face": "Kein Gesicht gefunden. Versuch es nochmal mit dem Gesicht in der Mitte.",
                      "scale": "0&nbsp;% = wie zwei Fremde, 100&nbsp;% = wie zwei Fotos derselben Person."}.items():
        assert german[key] == text, key
    assert german["start_line"].format(n=119) == ("Schau in die Kamera. Eine KI vergleicht dein Gesicht mit 119 "
                                                  "bekannten Promis und findet deinen Zwilling.")
    assert app.number(1747, "de") == "1.747" and app.number(1747, "en") == "1,747"


def test_german_is_the_default():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    assert demo.title == "Wer ist das?"
    assert "Welchem Promi siehst du ähnlich?" in by_id(demo, "start-text").value
    assert by_id(demo, "take-photo").value == "Foto machen" and by_id(demo, "upload").label == "oder Foto hochladen"
    assert by_id(demo, "try-again").value == "Nochmal" and by_id(demo, "points").label == "Gesichtspunkte zeigen"
    assert by_id(demo, "model").value == "Was sagt unser eigenes Modell?"
    assert 'data-lang="de" lang="de" aria-pressed="true"' in by_id(demo, "lang").value
    assert 'data-lang="en" lang="en" aria-pressed="false"' in by_id(demo, "lang").value
    assert event_named(demo, "show").inputs[-1].value == "de"  # the language state
    assert "document.documentElement.lang = 'de'" in app.ON_LOAD
    assert 'html[lang="de"] #camera::after { content: "Gesicht hierhin" !important; }' in app.CSS
    assert 'html[lang="en"] #camera::after { content: "Put your face here" !important; }' in app.CSS


def test_switch_sits_in_the_header_next_to_the_privacy_line():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    switch, privacy = by_id(demo, "lang"), by_id(demo, "not-saved")
    assert switch.parent is privacy.parent and switch.parent.children.index(switch) == 1  # right of the line
    assert "la-header" in switch.parent.parent.elem_classes
    html_switch = app.lang_switch_html("en")
    assert html_switch.startswith('<div class="lang-switch" role="group" aria-label="Language">')
    assert '>DE</button> | <button' in html_switch and 'aria-label="Deutsch"' in html_switch
    assert 'data-lang="en" lang="en" aria-pressed="true" aria-label="English">EN</button>' in html_switch
    assert "trigger('click', {lang: button.dataset.lang})" in app.LANG_JS and switch.js_on_load == app.LANG_JS


def test_switching_changes_all_texts_and_keeps_the_result_and_the_model():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    [switch] = events_named(demo, "switch_language")
    state, model, you, pick = inputs_of_show(demo)
    points = by_id(demo, "points")
    # only texts: the result, the photo, the tapped person, the model and the face points are not touched
    assert not {state, model, you, pick} & set(switch.outputs)
    out = switch_to(demo, "en", model="ours", key="no_face", view='<img class="you-photo" alt="Du" src="data:x">')
    language = event_named(demo, "show").inputs[-1]
    assert out[language] == "en"
    assert out[by_id(demo, "brand")] == '<span class="brand">Who is it?</span>'
    assert out[by_id(demo, "not-saved")] == '<span class="note">Your photo is not saved</span>'
    assert "Which celebrity do you look like?" in out[by_id(demo, "start-text")]
    assert out[by_id(demo, "take-photo")] == "Take a photo" and out[by_id(demo, "upload")]["label"] == "or upload a photo"
    assert by_id(demo, "camera") not in out  # an update would draw the webcam again and stop it
    assert out[by_id(demo, "guide")] == app.guide_html("en")
    assert out[by_id(demo, "try-again")] == "Try again"
    assert out[by_id(demo, "model")] == "Show the ready-made model"  # for the model on screen (ours)
    assert out[points] == {"__type__": "update", "label": "Show face points"}  # the label, not the value
    assert "like two strangers" in out[by_id(demo, "footnote")]
    assert "No face found. Try again" in out[by_id(demo, "start-note")]  # a note on screen is translated
    assert out[by_id(demo, "you")] == '<img class="you-photo" alt="You" src="data:x">'  # same photo, new alt
    assert 'aria-pressed="true"' in out[by_id(demo, "lang")].split("EN</button>")[0].split('data-lang="en"')[1]
    # then show() draws the stored result in the new language (no search), then the page's lang and title
    show_after = [s for s in events_named(demo, "show") if s.trigger_after == index_of(demo, switch)]
    assert show_after
    page = [f for f in demo.fns.values() if f.trigger_after == index_of(demo, show_after[0])]
    assert page and page[0].js == app.SET_PAGE_LANG and page[0].inputs == []
    # a gr.State never reaches the browser, so the JS reads the pressed button of the switch
    assert """querySelector('#lang button[aria-pressed="true"]')?.dataset.lang""" in app.SET_PAGE_LANG
    assert "document.documentElement.lang = lang" in app.SET_PAGE_LANG
    assert '"en": "Camera preview"' in app.SET_PAGE_LANG  # the camera's hidden label is set in the browser
    assert '"de": "Wer ist das?"' in app.SET_PAGE_LANG and '"en": "Who is it?"' in app.SET_PAGE_LANG


def test_the_result_is_drawn_again_in_the_new_language():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    found = found_for(demo)
    shown = event_named(demo, "show").fn
    german, english = shown(found, "ours", "photo.jpg", "Bob B", "de"), shown(found, "ours", "photo.jpg", "Bob B", "en")
    title, also, caption, badge = (by_id(demo, i) for i in ("title", "also", "twin-caption", "badge"))
    assert "Du siehst am meisten aus wie" in german[title] and "unter 119 bekannten Promis" in german[title]
    assert "You look most like" in english[title] and "well-known</span> celebrities" in english[title]
    assert german[caption] == '<p class="figcap">Dein Zwilling · Unser Modell</p>'
    assert english[caption] == '<p class="figcap">Your twin · Our model</p>'
    assert "Ähnlich" in german[badge] and "Similar" in english[badge]
    assert "Sieht auch aus wie · antippen zum Tauschen" in german[also]
    twin = by_id(demo, "twin")
    assert german[twin]["label"] == german[twin]["alt_text"] == "Dein Zwilling"
    assert english[twin]["alt_text"] == "Your twin"
    # the same people and %, only the words change
    for key in (title, badge):
        assert re.findall(r"ours/p\d|\d+&nbsp;%", german[key]) == re.findall(r"ours/p\d|\d+&nbsp;%", english[key])
    assert german[twin]["value"] is english[twin]["value"]


def test_try_again_keeps_the_language():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    [again] = events_named(demo, "start_over")
    language = event_named(demo, "show").inputs[-1]
    assert again.inputs == [language] and language not in again.outputs  # read, never written
    assert again.fn("en")[by_id(demo, "model")] == "What does our own model say?"
    assert again.fn("de")[by_id(demo, "model")] == "Was sagt unser eigenes Modell?"
    # after the camera is open again, the browser sets the page's language texts again (the camera's hidden label)
    assert any(f.js == app.SET_PAGE_LANG for f in demo.fns.values()
               if f.trigger_after is not None and demo.fns[f.trigger_after].js == app.OPEN_CAMERA)
    # the other events also take the language and do not change it
    for name in ("take_photo", "uploaded", "switch_model", "redraw", "show"):
        event = event_named(demo, name)
        assert event.inputs[-1] is language and language not in event.outputs, name


def test_notes_and_the_steps_in_both_languages():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    out = list(event_named(demo, "take_photo").fn("", "de"))[-1]
    assert "Die Kamera ist nicht bereit." in out[by_id(demo, "start-note")]
    first = list(event_named(demo, "uploaded").fn("photo.jpg", "de"))[0]
    assert "Suche deinen Zwilling …" in first[by_id(demo, "start-note")]
    assert app.note_for("", "de") == "" and app.note_for("no_face", "en") == app.note_html(app.TEXT["en"]["no_face"])
    assert "Promi-Zwilling sehen und auswählen" in app.guide_html("de")
    assert app.relabel_you("", "en") == ""


def test_unknown_language_in_a_click_changes_nothing():
    demo = app.build_demo(fake_matchers(), you_photo=fake_you)
    language = event_named(demo, "show").inputs[-1]
    assert switch_to(demo, "fr") == {language: gr.skip()}
