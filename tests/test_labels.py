import csv

import pytest

from crossview import eval as eval_mod


def write_labels(root, rows, header=("tacticam_track", "broadcast_track")):
    path = root / "data" / "labels.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def test_load_labels_reads_pairs(tmp_path):
    write_labels(tmp_path, [(3, 11), (4, 12)])

    labels = eval_mod.load_labels(tmp_path)

    assert labels == {3: 11, 4: 12}


def test_load_labels_returns_none_without_file(tmp_path):
    assert eval_mod.load_labels(tmp_path) is None


def test_load_labels_rejects_wrong_columns(tmp_path):
    write_labels(tmp_path, [(3, 11)], header=("left", "right"))

    with pytest.raises(ValueError):
        eval_mod.load_labels(tmp_path)


def test_load_labels_skips_bad_rows(tmp_path):
    write_labels(tmp_path, [("x", "y"), (5, 6)])

    assert eval_mod.load_labels(tmp_path) == {5: 6}


def test_labels_eval_says_not_measured_without_labels(tmp_path):
    result = eval_mod.labels_eval(tmp_path)

    assert result["status"] == "not_measured"
    assert result["labelled_pairs"] == 0
    assert result["documentation"] == "docs/LABELLING.md"
