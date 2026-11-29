"""Test for app/app.py, offline (untrained face model, tiny fake gallery)."""

import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import app  # noqa: E402

from whoisit.gallery import embed_pretrained, load_pretrained  # noqa: E402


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
    assert {c.split(" (")[0] for c in captions} == {"Ann A", "Bob B", "Cy C"}
    assert all(image.shape == (112, 112, 3) for image, _ in result)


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
    return lambda: {caption.split(" (")[0]: image.shape for image, caption in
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


def test_no_meta_csv_means_crops(tmp_path):
    assert app.original_photos(tmp_path) == {}


def test_rows_have_the_same_layout_and_show_whole_photos():
    # the celebrity twin (1 photo) must not be stretched over the full width
    for label in ["Most similar faces", "Your celebrity twin"]:
        row = app.result_gallery(label)
        assert (row.label, row.columns, row.fit_columns, row.object_fit) == (label, 3, False, "contain")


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
