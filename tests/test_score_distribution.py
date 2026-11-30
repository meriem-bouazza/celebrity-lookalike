"""Tests for the score distribution, with small fake galleries in tmp_path."""
import csv

import numpy as np
import pytest

from whoisit import score_distribution as sd


def fake_gallery(people=20, photos=3, seed=0):
    # each person has a center; their photos are close to it, so same-person scores are high
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(people, 64))
    embeddings = np.repeat(centers, photos, axis=0) + 0.3 * rng.normal(size=(people * photos, 64))
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    identities = np.repeat([f"P_{i}" for i in range(people)], photos)
    return embeddings.astype(np.float32), identities


def save_gallery(folder, model_name, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    embeddings, identities = fake_gallery(seed=seed)
    np.savez(folder / f"{model_name}.npz", embeddings=embeddings, identities=identities,
             image_paths=np.array([f"p{i}.jpg" for i in range(len(identities))]))


def test_pair_scores_counts_every_pair_once():
    embeddings, identities = fake_gallery(people=20, photos=3)
    # small blocks, so a block ends in the middle of a person
    strangers, same = sd.pair_scores(embeddings, identities, block=7)
    # 60 photos: 60 * 59 / 2 = 1770 pairs, 20 people * 3 same-person pairs = 60
    assert (len(strangers), len(same)) == (1710, 60)
    full = embeddings @ embeddings.T
    i, j = np.triu_indices(60, k=1)
    is_same = identities[i] == identities[j]
    assert np.allclose(np.sort(strangers), np.sort(full[i, j][~is_same]), atol=1e-6)
    assert np.allclose(np.sort(same), np.sort(full[i, j][is_same]), atol=1e-6)
    assert np.median(same) > np.median(strangers)


def test_look_alike_scale():
    # 100 % is the 90th percentile of the same person; the median does not count
    scale = {"stranger_median": 0.0, "same_median": 0.3, "same_p90": 0.5}
    assert sd.look_alike(0.0, scale) == 0
    assert sd.look_alike(0.25, scale) == 50
    assert sd.look_alike(0.296, scale) == 59  # whole numbers
    assert sd.look_alike(0.3, scale) == 60  # the same-person median is not 100 %
    assert sd.look_alike(0.5, scale) == 100


def test_look_alike_is_clipped():
    scale = {"stranger_median": 0.1, "same_median": 0.4, "same_p90": 0.6}
    assert sd.look_alike(-0.5, scale) == 0
    assert sd.look_alike(0.99, scale) == 100


def test_scale_file(tmp_path):
    # same person 0.0 .. 1.0 in 11 steps: median 0.5, 90th percentile 0.9
    strangers, same = np.array([0.0, 0.1, 0.3]), np.linspace(0, 1, 11)
    sd.save_scale(tmp_path, "ours", strangers, same)
    assert sd.load_scale(tmp_path, "ours") == {"stranger_median": pytest.approx(0.1),
                                               "same_median": pytest.approx(0.5), "same_p90": pytest.approx(0.9)}


def test_missing_or_old_file_gives_none(tmp_path):
    assert sd.load_scale(tmp_path, "pretrained") is None
    # written before same_p90
    sd.scale_path(tmp_path, "pretrained").write_text('{"stranger_median": 0.0, "same_median": 0.5}')
    assert sd.load_scale(tmp_path, "pretrained") is None


def test_main_writes_files_table_and_picture(tmp_path, capsys):
    root = tmp_path / "gallery"
    for gallery in ("big", "celeb"):
        for seed, model_name in enumerate(("pretrained", "ours")):
            save_gallery(root / gallery, model_name, seed)
    table, out = tmp_path / "tables" / "score.csv", tmp_path / "figures" / "score.png"
    sd.main(["--gallery-root", str(root), "--table", str(table), "--out", str(out)])

    with table.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    # the scale file has the same medians as the table
    scale = sd.load_scale(root / "big", "pretrained")
    assert f"{scale['stranger_median']:.3f}" == rows[0]["strangers_median"]
    assert f"{scale['same_median']:.3f}" == rows[0]["same_median"]
    assert f"{scale['same_p90']:.3f}" == rows[0]["same_p90"]
    assert float(rows[0]["same_p90"]) > float(rows[0]["same_median"])
    assert sd.load_scale(root / "celeb", "ours") is not None
    assert [(row["gallery"], row["model"]) for row in rows] == [
        ("big", "pretrained"), ("big", "ours"), ("celeb", "pretrained"), ("celeb", "ours")]
    assert rows[0]["stranger_pairs"] == "1710"
    assert float(rows[0]["same_median"]) > float(rows[0]["strangers_p99"]) > float(rows[0]["strangers_median"])
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert "saved" in capsys.readouterr().out


def test_missing_gallery_is_skipped(tmp_path, capsys):
    root = tmp_path / "gallery"
    save_gallery(root / "celeb", "pretrained")
    table, out = tmp_path / "score.csv", tmp_path / "score.png"
    sd.main(["--gallery-root", str(root), "--table", str(table), "--out", str(out)])
    printed = capsys.readouterr().out
    assert "skipped" in printed and "no picture" in printed
    assert not out.exists()
    assert len(table.read_text(encoding="utf-8").splitlines()) == 2


def test_no_scale_without_same_person_pairs(tmp_path, capsys):
    # one photo per person: strangers only
    embeddings, identities = fake_gallery(people=10, photos=1)
    (tmp_path / "big").mkdir()
    np.savez(tmp_path / "big" / "pretrained.npz", embeddings=embeddings, identities=identities,
             image_paths=np.array([f"p{i}.jpg" for i in range(10)]))
    sd.main(["--gallery-root", str(tmp_path), "--table", str(tmp_path / "t.csv"), "--out", str(tmp_path / "p.png")])
    assert "no scale" in capsys.readouterr().out
    assert sd.load_scale(tmp_path / "big", "pretrained") is None


def test_no_gallery_gives_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no gallery"):
        sd.main(["--gallery-root", str(tmp_path), "--table", str(tmp_path / "t.csv")])
