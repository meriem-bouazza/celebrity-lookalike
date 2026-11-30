"""Tests for the error analysis picture, with a small made-up error_analysis.csv."""
import csv

import pytest

from whoisit import plot_errors

HEADER = ["loss", "n", "attribute", "seeds", "with_photos", "without_photos", "top1_with",
          "top1_without", "difference_mean", "difference_min", "difference_max"]


def make_rows(ns=(2, 20)):
    rows = []
    for loss in ("arcface", "ce"):
        for n in ns:
            for i, name in enumerate(plot_errors.ATTRIBUTES):
                # glasses help with N = 2 and hurt with N = 20, like in the real table
                mean = 10.0 if n == 2 else -4.0
                mean += i
                rows.append([loss, n, name, 3, 50, 950, 30, 20, mean, mean - 1, mean + 2])
    return rows


def save_table(path, rows, header=HEADER):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def run_main(tmp_path, *extra):
    out = tmp_path / "figures" / "error_analysis.png"
    plot_errors.main(["--table", str(tmp_path / "tables" / "error_analysis.csv"),
                      "--out", str(out), *extra])
    return out


def test_png_is_written(tmp_path, capsys):
    save_table(tmp_path / "tables" / "error_analysis.csv", make_rows())
    out = run_main(tmp_path)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    printed = capsys.readouterr().out
    assert "ce n=2 Eyeglasses: +10.00 (+9.00 to +12.00)" in printed
    assert "arcface n=20 Eyeglasses: -4.00 (-5.00 to -2.00)" in printed
    assert "saved" in printed


def test_load_bars(tmp_path):
    table = save_table(tmp_path / "error_analysis.csv", make_rows())
    bars = plot_errors.load_bars(table, [2, 20])
    # 2 losses x 2 N x 5 attributes
    assert len(bars) == 20
    assert bars["ce", 20, "Blurry"] == {"seeds": 3, "mean": -2.0, "low": -3.0, "high": 0.0}


def test_other_n_values(tmp_path):
    save_table(tmp_path / "tables" / "error_analysis.csv", make_rows(ns=(2, 5, 20)))
    assert run_main(tmp_path, "--n", "5").exists()


def test_missing_row_gives_an_error(tmp_path):
    rows = [row for row in make_rows() if not (row[0] == "ce" and row[1] == 20 and row[2] == "Male")]
    save_table(tmp_path / "tables" / "error_analysis.csv", rows)
    with pytest.raises(SystemExit, match="no row for loss ce, n 20, Male"):
        run_main(tmp_path)
    assert not (tmp_path / "figures").exists()


def test_two_rows_for_one_bar_give_an_error(tmp_path):
    rows = make_rows()
    save_table(tmp_path / "tables" / "error_analysis.csv", rows + [rows[0]])
    with pytest.raises(SystemExit, match="two rows for loss arcface, n 2, Eyeglasses"):
        run_main(tmp_path)


def test_missing_column_gives_an_error(tmp_path):
    header = [name for name in HEADER if name != "difference_max"]
    rows = [row[:-1] for row in make_rows()]
    save_table(tmp_path / "tables" / "error_analysis.csv", rows, header)
    with pytest.raises(SystemExit, match="no column difference_max"):
        run_main(tmp_path)


def test_missing_table_gives_an_error(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        run_main(tmp_path)
