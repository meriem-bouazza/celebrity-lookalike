"""Tests for the rule that picks the ArcFace setting (docs/decisions.md, 2026-11-17)."""

import json

import pytest

from whoisit.pick_setting import load_scores, pick


def test_best_score_wins():
    scores = {(20, 0.5): 30.0, (10, 0.5): 27.0, (20, 0.3): 33.0, (10, 0.3): 31.5}
    assert pick(scores) == (20, 0.3)


def test_equal_within_one_point_takes_fewer_epochs():
    scores = {(20, 0.5): 30.0, (10, 0.5): 27.0, (20, 0.3): 33.0, (10, 0.3): 32.0}
    assert pick(scores) == (10, 0.3)


def test_still_equal_takes_margin_05():
    scores = {(20, 0.5): 30.0, (10, 0.5): 32.5, (20, 0.3): 33.0, (10, 0.3): 32.0}
    assert pick(scores) == (10, 0.5)


def test_just_over_one_point_is_not_equal():
    scores = {(20, 0.5): 33.0, (10, 0.5): 31.9}
    assert pick(scores) == (20, 0.5)


def write_run(folder, n, epochs, margin, top1):
    folder.mkdir(parents=True)
    loss, seed = folder.name.split("_")[0], int(folder.name.split("seed")[1].split("_")[0])
    options = {"loss": loss, "n": n, "seed": seed, "epochs": epochs, "margin": margin}
    (folder / "result.json").write_text(json.dumps({"options": options, "final": {"top1": top1}}))


def test_score_is_mean_top1_of_n2_and_n20_in_percent(tmp_path):
    write_run(tmp_path / "old" / "arcface_n2_seed42_ep20", 2, 20, 0.5, 0.18)
    write_run(tmp_path / "old" / "arcface_n20_seed42_ep20", 20, 20, 0.5, 0.40)
    write_run(tmp_path / "old" / "arcface_n5_seed42_ep20", 5, 20, 0.5, 0.99)  # other N: not used
    write_run(tmp_path / "old" / "arcface_n2_seed43_ep20", 2, 20, 0.5, 0.99)  # other seed: not used
    write_run(tmp_path / "old" / "ce_n2_seed42_ep20", 2, 20, 0.5, 0.99)  # other loss: not used
    write_run(tmp_path / "m0.3_ep10" / "arcface_n2_seed42_ep10", 2, 10, 0.3, 0.20)
    write_run(tmp_path / "m0.3_ep10" / "arcface_n20_seed42_ep10", 20, 10, 0.3, 0.44)
    scores = load_scores([tmp_path / "old", tmp_path / "m0.3_ep10"])
    assert scores == {(20, 0.5): pytest.approx(29.0), (10, 0.3): pytest.approx(32.0)}


def test_setting_with_missing_run_stops(tmp_path):
    write_run(tmp_path / "m0.3_ep10" / "arcface_n2_seed42_ep10", 2, 10, 0.3, 0.20)
    with pytest.raises(SystemExit, match="N = 20"):
        load_scores([tmp_path / "m0.3_ep10"])
