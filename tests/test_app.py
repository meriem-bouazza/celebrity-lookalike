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


def write_originals(folder):
    # meta.csv like preprocess.py writes it: Ann's originals relative to the start folder (like LFW),
    # Bob's relative to a root (like data/celeb_raw), Cy's original is missing
    originals = {"lfw/Ann_A/a0.jpg": (250, 250), "lfw/Ann_A/a1.jpg": (250, 250), "raw/Bob_B/b.jpg": (300, 200)}
    for path, size in originals.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / path), np.zeros((*size, 3), dtype=np.uint8))
    rows = ["image_path,identity,source_path",
            "images/p0.jpg,Ann_A,lfw/Ann_A/a0.jpg",
            "images/p1.jpg,Ann_A,lfw/Ann_A/a1.jpg",
            "images/p2.jpg,Bob_B,Bob_B/b.jpg",
            "images/p3.jpg,Cy_C,Cy_C/missing.jpg"]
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


def test_rows_have_the_same_layout_and_show_whole_photos():
    # the celebrity twin (1 photo) must not be stretched over the full width
    for label in ["Most similar faces", "Your celebrity twin"]:
        row = app.result_gallery(label)
        assert (row.label, row.columns, row.fit_columns, row.object_fit) == (label, 3, False, "contain")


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
