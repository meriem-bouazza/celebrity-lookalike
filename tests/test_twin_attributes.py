"""Tests for the attribute check of the twins (#110), with the fake data of the error analysis tests."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
from test_error_analysis import NAMES, make_data, make_run  # noqa: E402

from whoisit import twin_attributes  # noqa: E402


def test_twin_is_the_nearest_photo_of_another_person():
    # photo 0 is closest to photo 1 (same person), but its twin must be photo 2
    embeddings = np.array([[1.0, 0.0], [0.99, 0.01], [0.8, 0.2], [0.0, 1.0]])
    labels = np.array([0, 0, 1, 2])
    assert list(twin_attributes.twin_index(embeddings, labels)) == [2, 2, 1, 2]


def test_random_partner_is_another_person_and_fixed_by_the_seed():
    labels = np.repeat(np.arange(5), 3)
    first = twin_attributes.random_index(labels, seed=0)
    assert (labels[first] != labels).all()
    assert (first == twin_attributes.random_index(labels, seed=0)).all()
    assert not (first == twin_attributes.random_index(labels, seed=1)).all()


def test_random_partner_of_the_same_sex():
    labels = np.repeat(np.arange(6), 2)
    male = np.array([True] * 6 + [False] * 6)
    index = twin_attributes.random_index(labels, seed=0, group=male)
    assert (labels[index] != labels).all()
    assert (male[index] == male).all()


def test_shared_attributes_by_hand():
    has = pd.DataFrame({"Male": [True, True, False], "Smiling": [True, False, False]})
    # photo 0 with photo 1: Male same, Smiling different; photo 1 with 2: Smiling same; photo 2 with 0: none
    shared = twin_attributes.shared_attributes(has, np.array([1, 2, 0]))
    assert shared == {"all": 1 / 3, "Male": 1 / 3, "Smiling": 1 / 3}


def run_main(tmp_path):
    twin_attributes.main(["--runs-dir", str(tmp_path / "runs"), "--attr-file", str(tmp_path / "attr.txt"),
                          "--aligned-dir", str(tmp_path / "aligned"), "--device", "cpu",
                          "--batch-size", "4", "--out-runs", str(tmp_path / "tables/runs.csv"),
                          "--out", str(tmp_path / "tables/mean.csv")])
    return (pd.read_csv(tmp_path / "tables/runs.csv", dtype=str),
            pd.read_csv(tmp_path / "tables/mean.csv", dtype=str))


def test_both_tables_are_written(tmp_path, capsys):
    make_data(tmp_path)
    for n in (10, 2):
        for seed in (42, 43):
            make_run(tmp_path / "runs", n=n, seed=seed)
    runs, mean = run_main(tmp_path)

    # 4 runs x ("all" + 6 attributes), sorted by n as a number, then seed
    assert len(runs) == 4 * (1 + len(NAMES))
    assert list(runs["attribute"][:2]) == ["all", NAMES[0]]
    assert list(runs["n"][::7]) == ["2", "2", "10", "10"]
    # the random partner does not depend on the model
    assert runs.groupby("attribute")["random"].nunique().eq(1).all()
    assert runs.groupby("attribute")["random_same_sex"].nunique().eq(1).all()
    # a partner of the same sex always has the same value for Male
    assert set(runs.loc[runs["attribute"] == "Male", "random_same_sex"]) == {"100.00"}

    assert list(mean.columns) == ["loss", "n", "attribute", "seeds", "twin_mean", "random_mean",
                                  "difference_mean", "difference_min", "difference_max",
                                  "random_same_sex_mean", "difference_same_sex_mean",
                                  "difference_same_sex_min", "difference_same_sex_max"]
    assert len(mean) == 2 * (1 + len(NAMES)) and set(mean["seeds"]) == {"2"}
    assert "test: 3 people, 9 photos" in capsys.readouterr().out


def test_missing_checkpoint_gives_an_error(tmp_path):
    make_data(tmp_path)
    make_run(tmp_path / "runs", seed=42, checkpoint=False)
    with pytest.raises(SystemExit, match="ce_n2_seed42_ep2"):
        run_main(tmp_path)
