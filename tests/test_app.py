"""Test for app/app.py, offline (untrained face model, tiny fake gallery)."""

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


def write_gallery(folder):
    # 4 gallery photos of 3 people; embeddings only need norm 1
    rng = np.random.default_rng(0)
    paths = [f"images/p{i}.jpg" for i in range(4)]
    for path in paths:
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / path), rng.integers(0, 256, (112, 112, 3), dtype=np.uint8))
    embeddings = rng.normal(size=(4, 512))
    np.savez(folder / "pretrained.npz", embeddings=embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True),
             identities=np.array(["Ann_A", "Ann_A", "Bob_B", "Cy_C"]), image_paths=np.array(paths))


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


def test_two_rows_with_big_gallery(tmp_path, fake_model, lfw_people):
    celeb, big = tmp_path / "celeb", tmp_path / "big"
    write_gallery(celeb)
    write_gallery(big)
    args = app.parse_args(["--gallery-dir", str(celeb), "--aligned-dir", str(celeb),
                           "--big-gallery-dir", str(big), "--big-aligned-dir", str(big)])
    rows = app.make_rows(args)
    assert list(rows) == ["pretrained"]
    assert [label for label, _ in rows["pretrained"]] == ["Most similar faces", "Your celebrity twin"]
    photo = str(next(iter(lfw_people.values()))[0])
    assert [len(match(photo)) for _, match in rows["pretrained"]] == [3, 1]


def test_one_row_without_big_gallery(tmp_path, fake_model):
    write_gallery(tmp_path)
    args = app.parse_args(["--gallery-dir", str(tmp_path), "--aligned-dir", str(tmp_path),
                           "--big-gallery-dir", str(tmp_path / "missing")])
    rows = app.make_rows(args)
    assert [label for label, _ in rows["pretrained"]] == ["Your Top 3 Look-Alikes"]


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
def two_rows(tmp_path, fake_model, monkeypatch):
    # the same 4 gallery photos in both galleries, like Shakira's photos in big and celeb
    celeb, big = tmp_path / "celeb", tmp_path / "big"
    write_gallery(celeb)
    write_gallery(big)
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    args = app.parse_args(["--gallery-dir", str(celeb), "--aligned-dir", str(celeb),
                           "--big-gallery-dir", str(big), "--big-aligned-dir", str(big)])
    return celeb, big, args


def test_same_gallery_photo_gives_same_caption_in_both_rows(two_rows):
    celeb, big, args = two_rows
    write_scale(big, -1.0, 1.0)
    # a different celeb scale must not be used, else the twin would show another %
    write_scale(celeb, -0.5, 0.2)
    write_scale(big, 5.0, 6.0, model_name="ours")  # the other model's scale must not be used either
    big_row, celeb_row = [match("photo.jpg") for _, match in app.make_rows(args)["pretrained"]]
    assert len(celeb_row) == 1
    assert celeb_row[0][1] == big_row[0][1]
    assert re.fullmatch(r".+ · \d+ % look-alike", celeb_row[0][1])
    # with the "ours" scale or clipping every value would be 0 %
    assert not celeb_row[0][1].endswith(" 0 % look-alike")


def test_no_big_scale_shows_raw_score_in_both_rows(two_rows):
    celeb, _, args = two_rows
    write_scale(celeb, -1.0, 1.0)  # the celeb scale is not used by the app
    big_row, celeb_row = [match("photo.jpg") for _, match in app.make_rows(args)["pretrained"]]
    assert all("look-alike" not in caption for _, caption in big_row + celeb_row)
    assert celeb_row[0][1] == big_row[0][1]


def test_one_row_uses_the_big_gallery_scale(tmp_path, fake_model, monkeypatch):
    # without big pretrained.npz there is one row, but a scale in the big folder is still used
    big = tmp_path / "big"
    big.mkdir()
    write_scale(big, -1.0, 1.0)
    write_gallery(tmp_path)
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    args = app.parse_args(["--gallery-dir", str(tmp_path), "--aligned-dir", str(tmp_path),
                           "--big-gallery-dir", str(big)])
    [(label, match)] = app.make_rows(args)["pretrained"]
    assert label == "Your Top 3 Look-Alikes"
    assert all("look-alike" in caption for _, caption in match("photo.jpg"))


def test_no_meta_csv_means_crops(tmp_path):
    assert app.original_photos(tmp_path) == {}


def fake_matchers(models=("pretrained", "ours"), rows=("Most similar faces", "Your celebrity twin")):
    # each match returns its model and row as caption, so a test sees which part gets which result
    return {name: [(label, lambda photo, points=False, name=name, label=label:
                    [(np.zeros((8, 8, 3), np.uint8), f"1. {name}/{label} · 50 % look-alike")])
                   for label in rows] for name in models}


def fake_you(photo, points):
    return np.full((8, 8, 3), 255 if points else 0, np.uint8)


def event_named(demo, name):
    [event] = [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == name]
    return event


def by_id(demo, elem_id):
    [block] = [b for b in demo.blocks.values() if getattr(b, "elem_id", None) == elem_id]
    return block


def test_demo_follows_design_a():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    switch = by_id(demo, "model")  # the pill at the top switches the model (design A), no tabs
    assert isinstance(switch, gr.Radio) and switch.visible is True
    assert switch.choices == [("Ready-made model", "pretrained"), ("Our model (ArcFace)", "ours")]
    assert not any(isinstance(b, (gr.Tab, gr.Gallery)) for b in demo.blocks.values())
    # the upload is the "You" tile until there is a result, then your photo (with points) takes its place
    assert by_id(demo, "photo").visible is True and by_id(demo, "you").visible is False
    assert by_id(demo, "new-photo").visible is False and by_id(demo, "new-photo").value == "New Photo"
    # hidden labels still name the controls for screen readers
    assert [by_id(demo, i).label for i in ("model", "photo", "you", "twin")] == [
        "Model", "Your photo", "You", "Your celebrity twin"]
    # show_label=False hides the label from screen readers too, so the page names them itself
    assert [by_id(demo, i).alt_text for i in ("you", "twin")] == ["You", "Your celebrity twin"]
    assert "aria-label" in app.ON_LOAD and "#model" in app.ON_LOAD
    assert demo.delete_cache == (300, 300)  # Gradio's file cache is still emptied every 5 minutes


def test_one_model_needs_no_switch():
    demo = app.build_demo(fake_matchers(models=("pretrained",)), examples=[], you_photo=fake_you)
    assert by_id(demo, "model").visible is False


def test_find_shows_the_chosen_model_and_switching_needs_no_new_search():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    find = event_named(demo, "find")
    out = find.fn("photo.jpg", False, "ours")
    assert out[by_id(demo, "you")]["visible"] is True and out[by_id(demo, "you")]["value"].max() == 0
    assert out[by_id(demo, "photo")]["visible"] is False and out[by_id(demo, "new-photo")]["visible"] is True
    assert "50&nbsp;%" in out[by_id(demo, "badge")] and app.MODEL_COLORS["ours"] in out[by_id(demo, "badge")]
    assert "ours/Your celebrity twin" in out[by_id(demo, "title")]  # the twin comes from the celebrity row
    assert "ours/Most similar faces" in out[by_id(demo, "also")]
    assert "Our model (ArcFace)" in out[by_id(demo, "twin-caption")]
    show = event_named(demo, "show")  # the pill only shows the other model's stored results
    found = out[show.inputs[0]]
    out = show.fn(found, "pretrained")
    assert "pretrained/Your celebrity twin" in out[by_id(demo, "title")]
    assert app.MODEL_COLORS["pretrained"] in out[by_id(demo, "badge")]
    assert "Ready-made model" in show.fn(None, "pretrained")[by_id(demo, "twin-caption")]  # before any search


def test_one_row_shows_number_one_as_twin():
    demo = app.build_demo(fake_matchers(models=("pretrained",), rows=("Your Top 3 Look-Alikes",)),
                          examples=[], you_photo=fake_you)
    out = event_named(demo, "find").fn("photo.jpg", False, "pretrained")
    assert "pretrained/Your Top 3 Look-Alikes" in out[by_id(demo, "title")]


def test_points_button_switches_and_redraws():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    shown, button = event_named(demo, "toggle_points").fn(False)
    assert shown is True and button["value"] == "Hide Face Points" and button["variant"] == "primary"
    shown, button = event_named(demo, "toggle_points").fn(True)
    assert shown is False and button["value"] == "Show Face Points"
    redraw = event_named(demo, "redraw")
    found = event_named(demo, "find").fn("photo.jpg", False, "pretrained")[redraw.inputs[0]]
    assert redraw.fn(found, "photo.jpg", True, "pretrained")[by_id(demo, "you")]["value"].max() == 255
    # no result yet: the button only switches. Gradio rejects an empty {}, so it skips the outputs
    assert redraw.fn(None, "photo.jpg", True, "pretrained") == {redraw.inputs[0]: gr.skip()}


def test_new_photo_brings_the_upload_back():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    out = event_named(demo, "new_photo").fn()
    assert out[by_id(demo, "photo")] == {"__type__": "update", "value": None, "visible": True}
    assert out[by_id(demo, "you")]["visible"] is False and out[by_id(demo, "badge")] == ""
    assert out[event_named(demo, "show").inputs[0]] is None  # the stored results are gone


def test_live_button_starts_and_stops_the_camera():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    live = by_id(demo, "live")
    assert isinstance(live, gr.Image) and live.streaming and live.sources == ["webcam"]
    assert live.visible is False  # the camera starts only after a click
    toggle = event_named(demo, "toggle_live")
    out = toggle.fn(False)
    assert out[live]["visible"] is True and out[by_id(demo, "photo")]["visible"] is False
    assert out[by_id(demo, "live-button")]["value"] == "Stop Live Camera"
    # one click is enough: the page presses Gradio's own webcam and record buttons afterwards
    assert any(f.js == app.START_CAMERA for f in demo.fns.values())
    out = toggle.fn(True)
    assert out[live]["visible"] is False and out[by_id(demo, "photo")]["visible"] is True
    assert out[by_id(demo, "live-button")]["value"] == "Live Camera"
    assert out[by_id(demo, "title")] == app.START_TITLE


def test_live_frames_refresh_the_result_and_hint_without_a_face():
    demo = app.build_demo(fake_matchers(), examples=[], you_photo=fake_you)
    stream = event_named(demo, "live")
    assert 1 <= stream.stream_every <= 2  # a frame every 1 to 2 seconds
    frame = np.zeros((8, 8, 3), np.uint8)
    out = stream.fn(frame, False, "ours")
    assert "ours/Your celebrity twin" in out[by_id(demo, "title")] and "50&nbsp;%" in out[by_id(demo, "badge")]
    assert list(stream.fn(None, False, "ours").values()) == [gr.skip()]  # no frame yet: nothing changes

    def no_face(photo, points=False):
        raise gr.Error("No face found.")
    demo = app.build_demo({"pretrained": [("Your celebrity twin", no_face)]}, examples=[], you_photo=fake_you)
    out = event_named(demo, "live").fn(frame, False, "pretrained")  # a hint, not an error
    assert out == {by_id(demo, "title"): app.NO_FACE_TITLE}


def test_look_alike_list_shows_photo_name_and_percent():
    image = np.zeros((40, 30, 3), np.uint8)
    out = app.look_alike_list([(image, "2. <i>Bob · 61 % look-alike"), (image, "3. Cy (0.40)")], "#C2410C")
    assert out.count('src="data:image/jpeg;base64,') == 2
    assert "&lt;i&gt;Bob" in out and "61&nbsp;%" in out and 'width="56" height="56"' in out and "#C2410C" in out
    assert "Cy (0.40)" in out
    assert app.look_alike_list([], "#C2410C") == ""


def test_face_off_one_row_and_two_rows():
    a, b, c, d = (np.full((4, 4, 3), i, np.uint8) for i in range(4))
    top3 = [(a, "1. Ann A · 72 % look-alike"), (b, "2. Bob B · 60 % look-alike"), (c, "3. Cy C · 51 % look-alike")]
    twin, badge, title, also = app.face_off([top3], "#2266C4")
    assert twin is a and "72&nbsp;%" in badge and "#2266C4" in badge and "Ann A" in title and "<h1" in title
    assert also == top3[1:]
    twin, badge, title, also = app.face_off([top3, [(d, "1. Dee D · 64 % look-alike")]], "#2266C4")
    assert twin is d and "64&nbsp;%" in badge and "Dee D" in title and also == top3


def test_face_off_raw_score_and_escaping():
    image = np.zeros((4, 4, 3), np.uint8)
    _, badge, title, _ = app.face_off([[(image, "1. <b>Ann (0.41)")]], "#2266C4")
    assert badge == ""  # no scale file: no % circle, the raw score stays in the name
    assert "&lt;b&gt;Ann (0.41)" in title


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


def fake_matchers(models=("pretrained", "ours"), rows=("Most similar faces", "Your celebrity twin")):
    # each match returns its model and row as caption, so a test sees which gallery gets which result
    return {name: [(label, lambda photo, name=name, label=label: [(np.zeros((8, 8, 3), np.uint8), f"{name}/{label}")])
                   for label in rows] for name in models}


def find_event(demo):
    [event] = [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "find"]
    return event


def test_demo_shows_both_models_side_by_side():
    demo = app.build_demo(fake_matchers(), examples=[])
    headings = [b for b in demo.blocks.values() if isinstance(b, gr.Markdown) and b.value.startswith("### ")]
    assert [h.value for h in headings] == ["### Ready-made model", "### Our model (ArcFace)"]
    # the two model columns are next to each other in one row (#106)
    assert isinstance(headings[0].parent.parent, gr.Row)
    assert headings[0].parent.parent is headings[1].parent.parent
    # each model has its own list for both rows of #87
    for heading in headings:
        assert [b.label for b in heading.parent.children if isinstance(b, gr.Gallery)] == [
            "Most similar faces", "Your celebrity twin"]
    assert not any(isinstance(b, gr.Radio) for b in demo.blocks.values())  # no model switch any more
    assert demo.delete_cache == (300, 300)  # Gradio's file cache is still emptied every 5 minutes


def test_find_button_fills_every_gallery_with_its_model_and_row():
    demo = app.build_demo(fake_matchers(), examples=[])
    event = find_event(demo)
    assert [type(component) for component in event.inputs] == [gr.Image]
    model_of = {f"### {label}": name for name, label in app.MODEL_LABELS.items()}
    results = event.fn("photo.jpg")
    assert len(results) == len(event.outputs) == 4
    for gallery, result in zip(event.outputs, results):
        assert result[0][1] == f"{model_of[gallery.parent.children[0].value]}/{gallery.label}"


def test_one_gallery_gets_a_single_value():
    # with one output Gradio wants the value itself, not a tuple of one
    demo = app.build_demo(fake_matchers(models=("pretrained",), rows=("Your Top 3 Look-Alikes",)), examples=[])
    result = find_event(demo).fn("photo.jpg")
    assert isinstance(result, list)
    assert result[0][1] == "pretrained/Your Top 3 Look-Alikes"


def test_examples_are_lfw_people_outside_the_gallery(tmp_path):
    photos = {"A_A": 1, "B_B": 2, "C_C": 1, "D_D": 1}
    rows = ["image_path,identity"]
    for name, count in photos.items():
        for i in range(count):
            path = tmp_path / f"{name}_{i}.jpg"
            path.touch()
            rows.append(f"{path},{name}")
    (tmp_path / "meta.csv").write_text("\n".join(rows))
    examples = app.example_photos(tmp_path / "meta.csv", k=2)
    assert examples == [str(tmp_path / "A_A_0.jpg"), str(tmp_path / "C_C_0.jpg")]
