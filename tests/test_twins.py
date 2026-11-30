"""Tests for whoisit.twins (#105): does the demo give everybody the same celebrity twin?"""

import numpy as np
import pytest

from whoisit import twins


def test_gini_is_zero_when_even_and_high_when_one_takes_all():
    assert twins.gini([5, 5, 5, 5]) == pytest.approx(0)
    assert twins.gini([0, 0, 0, 20]) == pytest.approx(0.75)  # (n - 1) / n for n = 4
    assert twins.gini([0, 0, 0, 0]) == 0


def test_expected_coverage_of_random_twins():
    assert twins.expected_coverage(people=1, visitors=3) == pytest.approx(1)
    assert twins.expected_coverage(people=2, visitors=1) == pytest.approx(1)
    assert twins.expected_coverage(people=2, visitors=2) == pytest.approx(1.5)  # 2 * (1 - 1/4)
    assert twins.expected_coverage(people=4, visitors=1, k=2) == pytest.approx(2)


def test_top_people_scores_each_person_by_best_photo():
    embeddings = np.array([[1, 0], [0.6, 0.8], [0, 1], [0.8, 0.6]])
    identities = np.array(["A", "B", "B", "C"])
    queries = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert twins.top_people(queries, embeddings, identities, k=2).tolist() == [["A", "C"], ["B", "C"]]


def test_twin_stats_counts_coverage_and_most_common():
    stats, counts = twins.twin_stats(np.array([["A"], ["A"], ["B"], ["A"]]), ["A", "B", "C", "D"])
    assert counts == {"A": 3, "B": 1, "C": 0, "D": 0}
    assert (stats["covered"], stats["people"], stats["visitors"]) == (2, 4, 4)
    assert (stats["most_common"], stats["most_common_count"]) == ("A", 3)
    assert stats["most_common_share"] == pytest.approx(0.75)
    assert stats["expected_covered"] == pytest.approx(4 * (1 - 0.75 ** 4))
    assert stats["gini"] == pytest.approx(twins.gini([3, 1, 0, 0]))


def test_visitors_are_lfw_people_with_one_photo_outside_the_galleries():
    lfw_rows = [{"image_path": "a1.jpg", "identity": "A"}, {"image_path": "b1.jpg", "identity": "B"},
                {"image_path": "b2.jpg", "identity": "B"}, {"image_path": "c1.jpg", "identity": "C"},
                {"image_path": "d1.jpg", "identity": "D"}]
    aligned_rows = [{"image_path": "images/a1.jpg", "identity": "A"}, {"image_path": "images/b1.jpg", "identity": "B"},
                    {"image_path": "images/c1.jpg", "identity": "C"}]  # D was not aligned (no face found)
    rows = twins.pick_visitors(lfw_rows, aligned_rows, gallery_people={"C"})
    assert [r["identity"] for r in rows] == ["A"]


def test_main_writes_tables_and_figure(tmp_path, monkeypatch):
    import csv
    import sys

    import cv2

    rng = np.random.default_rng(0)
    aligned = tmp_path / "aligned"
    (aligned / "images").mkdir(parents=True)
    lfw = ["image_path,identity"]
    meta = ["image_path,identity"]
    for name in ["V1", "V2", "V3"]:
        cv2.imwrite(str(aligned / "images" / f"{name}.jpg"), rng.integers(0, 256, (112, 112, 3), dtype=np.uint8))
        lfw.append(f"{name}.jpg,{name}")
        meta.append(f"images/{name}.jpg,{name}")
    (tmp_path / "lfw.csv").write_text("\n".join(lfw))
    (aligned / "meta.csv").write_text("\n".join(meta))
    for folder, people in (("celeb", ["A", "B"]), ("big", ["A", "B", "C", "D"])):
        (tmp_path / folder).mkdir()
        for model in ("pretrained", "ours"):
            e = rng.normal(size=(len(people), 512))
            np.savez(tmp_path / folder / f"{model}.npz", embeddings=e / np.linalg.norm(e, axis=1, keepdims=True),
                     identities=np.array(people), image_paths=np.array([f"{p}.jpg" for p in people]))
    fake = (lambda device: None, lambda model, faces, device: (lambda e: e / np.linalg.norm(e, axis=1, keepdims=True))(
        np.random.default_rng(len(faces)).normal(size=(len(faces), 512))))
    monkeypatch.setitem(twins.MODELS, "pretrained", fake)
    monkeypatch.setitem(twins.MODELS, "ours", fake)
    monkeypatch.setattr(sys, "argv", ["twins", "--celeb-gallery-dir", str(tmp_path / "celeb"),
                                      "--big-gallery-dir", str(tmp_path / "big"), "--aligned-dir", str(aligned),
                                      "--metadata", str(tmp_path / "lfw.csv"), "--out", str(tmp_path / "t.csv"),
                                      "--counts-out", str(tmp_path / "c.csv"), "--figure", str(tmp_path / "f.png")])
    twins.main()
    with open(tmp_path / "t.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["model"], r["row"], r["people"], r["visitors"]) for r in rows] == [
        ("pretrained", "celebrity twin", "2", "3"), ("pretrained", "big gallery top 3", "4", "3"),
        ("ours", "celebrity twin", "2", "3"), ("ours", "big gallery top 3", "4", "3")]
    assert (tmp_path / "f.png").stat().st_size > 0
