import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from whoisit import gallery
from whoisit.data import big_gallery
from whoisit.data.preprocess import META_COLUMNS

REPO = Path(__file__).resolve().parents[1]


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
    make_report(tmp_path / "overlap_celeb.txt", ["Tom_Hardy", "Not_In_Any_Folder"])
    return tmp_path


def run_main(tmp_path):
    big_gallery.main(["--lfw-dir", str(tmp_path / "lfw"), "--celeb-dir", str(tmp_path / "celeb"),
                      "--overlap", str(tmp_path / "overlap_lfw.txt"), str(tmp_path / "overlap_celeb.txt"),
                      "--out-dir", str(tmp_path / "big")])


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_every_person_once_and_excluded_left_out(setup, capsys):
    run_main(setup)
    rows = read_rows(setup / "big" / "meta.csv")
    sources = {row["identity"]: row["source"] for row in rows}
    # Bill_Gates from the celebrity folder, George_W_Bush and Tom_Hardy excluded, Only_One has 1 photo
    assert sources == {"Bill_Gates": "celeb", "Zoe_Saldana": "celeb", "Ann_Lee": "lfw"}
    out = capsys.readouterr().out
    assert "in both, celebrity version used: 1 people" in out
    assert "left out as likely CelebA training people: 2 people (3 names in" in out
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


def test_gallery_can_be_built_from_the_big_folder(setup, monkeypatch):
    run_main(setup)

    def fake_embed(model, faces, device):
        # one number per photo from its colour, enough to check the rows reach the gallery
        x = np.zeros((len(faces), 512))
        x[:, 0], x[:, 1] = 1.0, faces[:, 0, 0, 0] / 255
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    monkeypatch.setitem(gallery.MODELS, "pretrained", (lambda device: None, fake_embed))
    stats = gallery.build_gallery(setup / "big", setup / "gallery" / "big" / "pretrained.npz")
    assert (stats["people"], stats["photos"]) == (3, 13)
    data = np.load(setup / "gallery" / "big" / "pretrained.npz")
    assert set(data["identities"]) == {"Bill_Gates", "Zoe_Saldana", "Ann_Lee"}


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


def test_real_overlap_reports_give_the_known_names():
    lfw = big_gallery.overlap_names(REPO / "results" / "overlap_lfw_celeba.txt")
    celeb = big_gallery.overlap_names(REPO / "results" / "overlap_celeb_celeba.txt")
    assert len(lfw) == 6 and "Conan_OBrien" in lfw
    assert len(celeb) == 20 and "Tom_Hardy" in celeb
