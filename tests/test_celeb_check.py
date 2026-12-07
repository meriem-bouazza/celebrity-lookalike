"""Tests for the automatic celebrity check, with small fake galleries in tmp_path."""
import csv

import cv2
import numpy as np
import pytest

from whoisit import celeb_check as cc
from whoisit.gallery import top_people


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_photo_key_is_the_same_for_all_path_forms():
    assert cc.photo_key("Ann_A/a1.jpg") == "Ann_A/a1.jpg"
    assert cc.photo_key("data/sklearn/lfw_home/lfw_funneled/Ann_A/a1.jpg") == "Ann_A/a1.jpg"
    assert cc.photo_key("C:\\raw\\Ann_A\\a1.jpg") == "Ann_A/a1.jpg"


def test_gallery_photos_are_never_queries(tmp_path):
    # Ann has 8 raw photos. a2 had no face, so the gallery took a1, a3, a4, a5 and a6.
    # meta.csv lists all aligned photos (also a7 and a8), so only the .npz says what the gallery uses.
    aligned = tmp_path / "aligned"
    ann = [f"a{i}" for i in range(1, 9) if i != 2]
    write_csv(aligned / "meta.csv", [{"image_path": f"images/Ann_A/{name}.jpg", "identity": "Ann_A",
                                      "source_path": f"Ann_A/{name}.jpg"} for name in ann])
    gallery = [f"images/Ann_A/a{i}.jpg" for i in (1, 3, 4, 5, 6)]
    np.savez(tmp_path / "celeb.npz", image_paths=np.array(gallery))
    used = cc.gallery_keys(tmp_path / "celeb.npz", aligned)
    assert used == {f"Ann_A/a{i}.jpg" for i in (1, 3, 4, 5, 6)}

    # Bob's photo b1 is in the big gallery with a full LFW path
    big = tmp_path / "big_aligned"
    write_csv(big / "meta.csv", [{"image_path": "images/Bob_B/b1.jpg", "identity": "Bob_B",
                                  "source_path": "data/sklearn/lfw_home/lfw_funneled/Bob_B/b1.jpg"}])
    np.savez(tmp_path / "big.npz", image_paths=np.array(["images/Bob_B/b1.jpg"]))
    used |= cc.gallery_keys(tmp_path / "big.npz", big)

    raw = [{"image_path": f"Ann_A/a{i}.jpg", "identity": "Ann_A"} for i in range(1, 9)]
    raw += [{"image_path": f"Bob_B/b{i}.jpg", "identity": "Bob_B"} for i in (1, 2)]
    raw += [{"image_path": "Cy_C/c1.jpg", "identity": "Cy_C"}]  # not in the gallery: not checked
    queries = [row["image_path"] for row in cc.query_rows(raw, used, {"Ann_A", "Bob_B"}, per_person=5)]
    # a2 is a query (no face in the gallery run, it may have one now); a6 is in the gallery
    assert queries == ["Ann_A/a2.jpg", "Ann_A/a7.jpg", "Ann_A/a8.jpg", "Bob_B/b2.jpg"]
    assert not set(queries) & used
    assert len(cc.query_rows(raw, used, {"Ann_A"}, per_person=2)) == 2


def test_gallery_photo_missing_in_meta_gives_an_error(tmp_path):
    write_csv(tmp_path / "meta.csv", [{"image_path": "images/A/a1.jpg", "identity": "A", "source_path": "A/a1.jpg"}])
    np.savez(tmp_path / "g.npz", image_paths=np.array(["images/A/a1.jpg", "images/A/a9.jpg"]))
    with pytest.raises(ValueError, match="a9"):
        cc.gallery_keys(tmp_path / "g.npz", tmp_path)


def unit(*angles):
    return np.array([[np.cos(a), np.sin(a)] for a in angles])


def test_ranks_top1_top5_and_mrr_on_a_hand_made_example():
    # 2-d embeddings at angles; the photos are not sorted by person
    gallery = unit(0.0, 1.0, 0.2, 2.0, 0.5)
    identities = ["Ann", "Bob", "Cy", "Ann", "Bob"]
    # query 1 is Ann at 0.05: Ann 0.05 away (photo 0), Cy 0.15, Bob 0.45 -> place 1
    # query 2 is Bob at 0.1: Ann and Cy are both 0.1 away, Bob 0.4 -> place 3
    # query 3 is Ann at 1.9: Ann's far photo (2.0) is the best one, so place 1 (best photo, not the mean)
    query = unit(0.05, 0.1, 1.9)
    ranks, right, first = cc.person_ranks(query, ["Ann", "Bob", "Ann"], gallery, identities)
    assert list(ranks) == [1, 3, 1]
    assert right[2] == pytest.approx(np.cos(0.1))
    assert list(first) == ["Ann", "Ann", "Ann"]
    assert cc.scores(ranks) == {"top1": "66.67", "top5": "100.00", "mrr": f"{(1 + 1 / 3 + 1) / 3:.3f}"}


def test_ranks_are_the_same_as_in_the_demo():
    rng = np.random.default_rng(0)
    gallery = rng.normal(size=(40, 8))
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    identities = rng.choice([f"P{i}" for i in range(12)], size=40)
    query = rng.normal(size=(15, 8))
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    query_ids = rng.choice(sorted(set(identities)), size=15)
    ranks, _, first = cc.person_ranks(query, query_ids, gallery, identities)
    for q, name, rank, top in zip(query, query_ids, ranks, first):
        demo = [person for person, _, _ in top_people(q, gallery, identities, k=len(set(identities)))]
        assert demo.index(name) + 1 == rank
        assert demo[0] == top


def test_person_not_in_gallery_gives_an_error():
    with pytest.raises(ValueError, match="Zed"):
        cc.person_ranks(unit(0.0), ["Zed"], unit(0.0), ["Ann"])


# end to end: each person has one color; the fake model's embedding is the mean color
COLORS = {"Ann_A": (255, 0, 0), "Bob_B": (0, 255, 0), "Cy_C": (0, 0, 255)}


def fake_embed(model, faces, device):
    x = faces.reshape(len(faces), -1, 3).mean(axis=1)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "MODELS", {"pretrained": (lambda device: None, fake_embed)})
    # a black photo has no face
    monkeypatch.setattr(cc, "detect_and_align", lambda image, device: None if image.max() < 10 else image)
    raw, raw_rows = tmp_path / "raw", []
    for name, color in COLORS.items():
        for i in range(4):
            path = raw / name / f"{name}_{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            black = name == "Bob_B" and i == 3
            cv2.imwrite(str(path), np.full((112, 112, 3), (0, 0, 0) if black else color[::-1], dtype=np.uint8))
            raw_rows.append({"image_path": f"{name}/{name}_{i}.png", "identity": name})
    write_csv(raw / "meta.csv", raw_rows)
    # photos 0 and 1 of each person are in both galleries; the big gallery also has Dan
    for gallery, extra in (("celeb", []), ("big", ["Dan_D"])):
        rows = [(name, f"{name}/{name}_{i}.png") for name in COLORS for i in (0, 1)] + [(n, f"{n}/x.png") for n in extra]
        write_csv(tmp_path / gallery / "aligned" / "meta.csv",
                  [{"image_path": f"images/{source}", "identity": name, "source_path": source} for name, source in rows])
        colors = [COLORS.get(name, (128, 128, 0)) for name, _ in rows]
        np.savez(tmp_path / gallery / "pretrained.npz", embeddings=fake_embed(None, np.array(colors, float), "cpu"),
                 identities=np.array([name for name, _ in rows]), image_paths=np.array([f"images/{s}" for _, s in rows]))
    return tmp_path


def test_main_writes_the_table(setup, capsys):
    out = setup / "celeb_check.csv"
    cc.main(["--raw-dir", str(setup / "raw"), "--models", "pretrained", "--out", str(out),
             "--celeb-gallery-dir", str(setup / "celeb"), "--celeb-aligned-dir", str(setup / "celeb" / "aligned"),
             "--big-gallery-dir", str(setup / "big"), "--big-aligned-dir", str(setup / "big" / "aligned")])
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    # photos 2 and 3 of 3 people are queries; Bob's photo 3 is black
    assert [(r["gallery"], r["people"], r["photos"], r["no_face"], r["gallery_people"]) for r in rows] == [
        ("celeb", "3", "5", "1", "3"), ("big", "3", "5", "1", "4")]
    assert all((r["top1"], r["top5"], r["mrr"]) == ("100.00", "100.00", "1.000") for r in rows)
    printed = capsys.readouterr().out
    assert "no face found in 1" in printed
    # same color as the gallery: every query looks like a copy of a gallery photo
    assert "5 photos with cosine >= 0.95" in printed
