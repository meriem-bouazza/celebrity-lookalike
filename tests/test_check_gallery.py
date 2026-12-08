"""Tests for whoisit.data.check_gallery (#123): a fake gallery with one photo of another person."""
import csv

import cv2
import numpy as np
import pytest

from whoisit.data import check_gallery as cg

DIM = 16


def person_embeddings(rng, center, n, noise=0.15):
    """n embeddings (norm 1) close to one direction: photos of the same person."""
    vectors = center + noise * rng.normal(size=(n, DIM))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@pytest.fixture
def fake():
    """Ann has 5 photos; her photo 3 is Bob's face. Bob and Cy have 4 normal photos each."""
    rng = np.random.default_rng(0)
    ann, bob, cy = np.eye(DIM)[0], np.eye(DIM)[1], np.eye(DIM)[2]
    ann_photos = person_embeddings(rng, ann, 5)
    ann_photos[3] = person_embeddings(rng, bob, 1)[0]  # the wrong face
    embeddings = np.concatenate([ann_photos, person_embeddings(rng, bob, 4), person_embeddings(rng, cy, 4)])
    people = ["Ann"] * 5 + ["Bob"] * 4 + ["Cy"] * 4
    rows = [{"identity": person, "source_path": f"{person}/{person}_{i}.jpg",
             "image_path": f"images/{person}/{person}_{i}.jpg"} for i, person in enumerate(people)]
    return rows, embeddings


def test_the_photo_of_another_person_is_far_below_the_usual_value(fake):
    rows, embeddings = fake
    identities = np.array([row["identity"] for row in rows])
    cosines = cg.cosine_to_others(embeddings, identities)
    usual = cg.usual_cosine(cosines, identities)
    drop = usual - cosines
    assert np.argmax(drop) == 3 and drop[3] > 0.5
    assert np.all(np.delete(drop, 3) < cg.DROP)  # nobody else is flagged
    assert cosines[3] < 0.3 and np.all(cosines[[0, 1, 2, 4]] > 0.6)


def test_cosine_to_others_leaves_the_photo_out():
    embeddings = np.array([[1.0, 0], [1, 0], [0, 1]])
    cosines = cg.cosine_to_others(embeddings, np.array(["A", "A", "A"]))
    # photo 0 against the mean of photos 1 and 2 = (0.5, 0.5): cos 45 degrees
    assert cosines[0] == pytest.approx(np.sqrt(0.5)) and cosines[2] == pytest.approx(0.0)
    assert np.isnan(cg.cosine_to_others(np.eye(2), np.array(["A", "B"]))).all()  # one photo: no value


def test_usual_value_is_the_median_of_the_other_photos():
    usual = cg.usual_cosine(np.array([0.9, 0.8, 0.1, 0.7]), np.array(["A", "A", "A", "B"]))
    assert usual[2] == pytest.approx(0.85)  # its own low value does not count
    assert usual[0] == pytest.approx(0.45) and np.isnan(usual[3])


@pytest.mark.parametrize("drop, faces, flag", [
    (0.6, 2, "wrong_face"), (0.6, 1, "other_person"), (0.6, None, "other_person"), (0.0, 0, "no_face"),
    (0.0, 3, "several_faces"), (0.1, 1, ""), (0.0, None, ""), (np.nan, 1, "")])
def test_flags(drop, faces, flag):
    assert cg.flag_of(drop, faces) == flag


def test_check_table_and_order(fake):
    rows, embeddings = fake
    faces = [1] * len(rows)
    faces[3] = 2  # the group photo: preprocess took the other face
    faces[7] = 2  # Bob's photo with a second face, but his own face was taken
    table = cg.check(rows, embeddings, faces, {"images/Ann/Ann_3.jpg": ["celeb", "big"]})
    assert [row["photo"] for row in cg.sure_first(table)] == ["Ann/Ann_3.jpg", "Bob/Bob_7.jpg"]
    wrong = table[3]
    assert wrong["flag"] == "wrong_face" and wrong["in_gallery"] == "celeb big" and wrong["faces"] == 2
    assert wrong["drop"] == pytest.approx(wrong["usual"] - wrong["cosine"], abs=0.002)
    assert table[7]["flag"] == "several_faces" and table[0]["flag"] == "" and table[0]["in_gallery"] == ""
    assert list(table[0]) == cg.COLUMNS


def test_sure_first_sorts_by_flag_then_by_drop():
    table = [{"flag": "several_faces", "drop": 0.0}, {"flag": "other_person", "drop": 0.3},
             {"flag": "", "drop": 0.9}, {"flag": "other_person", "drop": 0.6}, {"flag": "wrong_face", "drop": 0.3}]
    assert [(row["flag"], row["drop"]) for row in cg.sure_first(table)] == [
        ("wrong_face", 0.3), ("other_person", 0.6), ("other_person", 0.3), ("several_faces", 0.0)]


class FakeDetector:
    def __init__(self, probs):
        self.probs = probs

    def detect(self, image):
        return (None, None) if self.probs is None else (np.zeros((len(self.probs), 4)), np.array(self.probs))


def test_count_faces_only_counts_sure_faces():
    image = np.zeros((20, 20, 3), np.uint8)
    assert cg.count_faces(image, FakeDetector([0.99, 0.95, 0.6])) == 2
    assert cg.count_faces(image, FakeDetector(None)) == 0


def test_gallery_photos(tmp_path):
    np.savez(tmp_path / "celeb.npz", image_paths=np.array(["images/A/1.jpg", "images/A/2.jpg"]))
    np.savez(tmp_path / "big.npz", image_paths=np.array(["images/A/1.jpg", "images/Z/9.jpg"]))
    used = cg.gallery_photos({"celeb": tmp_path / "celeb.npz", "big": tmp_path / "big.npz",
                              "gone": tmp_path / "missing.npz"})
    assert used == {"images/A/1.jpg": ["celeb", "big"], "images/A/2.jpg": ["celeb"], "images/Z/9.jpg": ["big"]}


def test_main_writes_the_table_and_prints_the_flagged_photos(fake, tmp_path, monkeypatch, capsys):
    rows, embeddings = fake
    aligned, raw = tmp_path / "aligned", tmp_path / "raw"
    for row in rows:
        for path in (aligned / row["image_path"], raw / row["source_path"]):
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.zeros((112, 112, 3), np.uint8))
    (raw / "Cy/Cy_12.jpg").unlink()  # a missing original: its faces are not counted
    with open(aligned / "meta.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image_path", "identity", "source_path"])
        writer.writeheader()
        writer.writerows(rows)
    np.savez(tmp_path / "celeb.npz", image_paths=np.array([row["image_path"] for row in rows[:4]]))
    monkeypatch.setattr(cg, "embed_crops", lambda aligned_dir, rows, device: embeddings)
    monkeypatch.setattr(cg, "MTCNN", lambda keep_all, device: FakeDetector([0.99]))
    out = tmp_path / "check.csv"
    cg.main(["--aligned-dir", str(aligned), "--raw-dir", str(raw), "--celeb-gallery", str(tmp_path / "celeb.npz"),
             "--big-gallery", str(tmp_path / "missing.npz"), "--out", str(out)])
    with open(out, newline="", encoding="utf-8") as file:
        table = list(csv.DictReader(file))
    assert len(table) == len(rows) and list(table[0]) == cg.COLUMNS
    assert [row["photo"] for row in table if row["flag"]] == ["Ann/Ann_3.jpg"]
    assert table[12]["faces"] == ""
    printed = capsys.readouterr().out
    assert "other_person   Ann/Ann_3.jpg" in printed and "(celeb)" in printed
    assert "1 originals not found" in printed and "4 of them are in a gallery" in printed


def test_closest_other_person(fake):
    rows, embeddings = fake
    identities = np.array([row["identity"] for row in rows])
    names, cosines = cg.closest_other(embeddings, identities)
    own = cg.cosine_to_others(embeddings, identities)
    assert names[3] == "Bob" and cosines[3] > own[3]  # Ann's wrong photo is closest to Bob
    assert names[0] in {"Bob", "Cy"} and cosines[0] < own[0]  # a normal photo is closest to its own person
    assert cg.closest_other(np.eye(2), np.array(["A", "A"]))[0] == ["", ""]


def test_closest_other_is_in_the_table(fake):
    rows, embeddings = fake
    table = cg.check(rows, embeddings, [1] * len(rows), {})
    assert table[3]["closest_other"] == "Bob" and table[3]["closest_cosine"] > table[3]["cosine"]
