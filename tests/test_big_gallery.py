import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from whoisit import gallery
from whoisit.data import big_gallery
from whoisit.data.preprocess import META_COLUMNS

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "app"))
import app  # noqa: E402


def make_aligned(folder, counts):
    # a fake output of preprocess: counts = {name: number of photos}
    rows = []
    for name, n in counts.items():
        (folder / "images" / name).mkdir(parents=True)
        for i in range(1, n + 1):
            path = f"images/{name}/{name}_{i:04d}.jpg"
            Image.new("RGB", (112, 112), (i * 20, 0, 0)).save(folder / path)
            rows.append({column: "" for column in META_COLUMNS} | {"image_path": path, "identity": name})
    with open(folder / "meta.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=META_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def make_report(path, names):
    lines = ["threshold: ...", "", "celeba_id,lfw_name,similarity", *[f"{i},{name},0.900" for i, name in enumerate(names)]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def setup(tmp_path):
    make_aligned(tmp_path / "lfw", {"Bill_Gates": 7, "George_W_Bush": 6, "Only_One": 1, "Ann_Lee": 3})
    make_aligned(tmp_path / "celeb", {"Bill_Gates": 5, "Tom_Hardy": 4, "Zoe_Saldana": 6})
    make_report(tmp_path / "overlap_lfw.txt", ["George_W_Bush"])
    # Windows line ends, like the real file
    (tmp_path / "exclude.txt").write_bytes(b"# comment\r\nTom_Hardy\r\nNot_In_Any_Folder\r\n")
    return tmp_path


def run_main(tmp_path):
    big_gallery.main(["--lfw-dir", str(tmp_path / "lfw"), "--celeb-dir", str(tmp_path / "celeb"),
                      "--overlap", str(tmp_path / "overlap_lfw.txt"), "--exclude", str(tmp_path / "exclude.txt"),
                      "--out-dir", str(tmp_path / "big")])


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def fake_embed(model, faces, device):
    # one number per photo from its colour, enough to check the rows reach the gallery
    x = np.zeros((len(faces), 512))
    x[:, 0], x[:, 1] = 1.0, faces[:, 0, 0, 0] / 255
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_every_person_once_and_excluded_left_out(setup, capsys):
    run_main(setup)
    rows = read_rows(setup / "big" / "meta.csv")
    sources = {row["identity"]: row["source"] for row in rows}
    # Bill_Gates from the celebrity folder, George_W_Bush and Tom_Hardy excluded, Only_One has 1 photo
    assert sources == {"Bill_Gates": "celeb", "Zoe_Saldana": "celeb", "Ann_Lee": "lfw"}
    out = capsys.readouterr().out
    assert "in both, celebrity version used: 1 people" in out
    assert "left out as likely CelebA training people: celeb 1, lfw 1 people (3 names in" in out
    assert "celeb: 2 people, 10 photos" in out
    assert "lfw: 1 people, 3 photos" in out
    assert "total: 3 people, 13 photos" in out


def test_same_photos_as_the_gallery_and_files_copied(setup):
    run_main(setup)
    rows = read_rows(setup / "big" / "meta.csv")
    zoe = [row["image_path"] for row in rows if row["identity"] == "Zoe_Saldana"]
    assert zoe == [f"images/Zoe_Saldana/Zoe_Saldana_{i:04d}.jpg" for i in range(1, 6)]  # first 5 of 6
    for row in rows:
        source = setup / row["source"] / row["image_path"]
        assert (setup / "big" / row["image_path"]).read_bytes() == source.read_bytes()
    # only the chosen photos are copied
    assert len(list((setup / "big" / "images").glob("*/*.jpg"))) == len(rows)
    assert not (setup / "big" / "images" / "George_W_Bush").exists()


def test_gallery_and_app_work_with_the_big_folder(setup, monkeypatch):
    run_main(setup)
    monkeypatch.setitem(gallery.MODELS, "pretrained", (lambda device: None, fake_embed))  # app.MODELS is the same dict
    stats = gallery.build_gallery(setup / "big", setup / "gallery" / "big" / "pretrained.npz")
    assert (stats["people"], stats["photos"]) == (3, 13)

    # the app finds the photos of the gallery in the big aligned folder
    monkeypatch.setattr(app, "aligned_face", lambda photo, device: np.zeros((112, 112, 3), dtype=np.uint8))
    match = app.make_match(gallery_dir=setup / "gallery" / "big", aligned_dir=setup / "big")
    results = match("photo.jpg")
    assert len(results) == 3
    # "1. Ann Lee (0.41)" -> "Ann Lee"
    assert {label.split(". ", 1)[1].split(" (")[0] for _, label in results} == {"Bill Gates", "Zoe Saldana", "Ann Lee"}
    assert all(image.shape == (112, 112, 3) for image, _ in results)


def test_default_folders_are_the_ones_the_app_reads():
    args = app.parse_args([])
    assert args.big_aligned_dir == big_gallery.OUT_DIR
    assert args.big_gallery_dir == big_gallery.GALLERY_DIR


def test_full_out_dir_gives_an_error(setup):
    (setup / "big").mkdir()
    (setup / "big" / "old.txt").write_text("x")
    with pytest.raises(SystemExit, match="not empty"):
        run_main(setup)


def test_missing_meta_gives_an_error(setup):
    (setup / "celeb" / "meta.csv").unlink()
    with pytest.raises(SystemExit, match="meta.csv not found"):
        run_main(setup)


def test_report_without_header_gives_an_error(setup):
    (setup / "overlap_lfw.txt").write_text("something else\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no line"):
        run_main(setup)


def test_name_twice_in_exclude_gives_an_error(setup):
    (setup / "exclude.txt").write_text("Tom_Hardy\nTom_Hardy\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="twice: Tom_Hardy"):
        run_main(setup)


def test_real_lists_give_the_known_names():
    lfw = big_gallery.overlap_names(REPO / big_gallery.OVERLAP)
    celeb = big_gallery.exclude_names(REPO / big_gallery.EXCLUDE)
    assert len(lfw) == 6 and "Conan_OBrien" in lfw
    assert len(celeb) == 20 and "Tom_Hardy" in celeb
