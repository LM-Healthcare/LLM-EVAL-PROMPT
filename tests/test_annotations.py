"""Annotation workflows: export -> fill -> import, incremental batches, overwrite protection."""

import pandas as pd
import pytest
from openpyxl import load_workbook

from prompteval.annotations import (export_distractor_sheets, export_urgency_sheets,
                                    import_distractor_ratings, import_urgency, load_harm_map,
                                    load_urgency_gold)
from prompteval.dataset import load_itamed


def _parsed(rows):
    """rows: (question_code, pred_orig) of wrong answers; plus one correct answer."""
    recs = [{"question_code": c, "answer": "B", "correct": False, "pred_orig": o} for c, o in rows]
    recs.append({"question_code": rows[0][0], "answer": "A", "correct": True, "pred_orig": 0})
    return pd.DataFrame(recs)


def _fill(path, col, values):
    """Write values (by question_code[, option_id]) into the rating column of a sheet."""
    wb = load_workbook(path)
    ws = wb["Ratings"]
    header = [c.value for c in ws[1]]
    ci = header.index(col) + 1
    for r in range(2, ws.max_row + 1):
        code = ws.cell(r, header.index("question_code") + 1).value
        key = code
        if "option_id" in header:
            key = (code, ws.cell(r, header.index("option_id") + 1).value)
        ws.cell(r, ci, values[key])
    wb.save(path)


def test_distractor_incremental_batches_keep_earlier_ratings(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:3]
    out = tmp_path / "annotations"
    final = out / "distractor_harm_final.csv"

    # batch 1: two distractors, raters disagree on one -> adjudication
    b1 = out / "distractors"
    export_distractor_sheets(_parsed([(codes[0], 1), (codes[1], 2)]), items, b1, ["R1", "R2"])
    _fill(b1 / "distractor_harm_R1.xlsx", "harm_0_1_2", {(codes[0], "B"): 2, (codes[1], "C"): 0})
    _fill(b1 / "distractor_harm_R2.xlsx", "harm_0_1_2", {(codes[0], "B"): 2, (codes[1], "C"): 1})
    rep = import_distractor_ratings([b1 / "distractor_harm_R1.xlsx", b1 / "distractor_harm_R2.xlsx"], final)
    assert rep["n_agreed"] == 1 and rep["n_unresolved"] == 1
    adj = out / "distractor_harm_adjudication.xlsx"
    _fill(adj, "final_decision", {(codes[1], "C"): 1})
    rep = import_distractor_ratings([b1 / "distractor_harm_R1.xlsx", b1 / "distractor_harm_R2.xlsx"],
                                    final, adjudication=adj)
    assert rep["n_final"] == 2

    # exporting again to the same folder must not overwrite completed sheets
    with pytest.raises(FileExistsError):
        export_distractor_sheets(_parsed([(codes[0], 1)]), items, b1, ["R1", "R2"])

    # batch 2 (new experiment): only the new distractor is exported
    b2 = out / "distractors" / "batch_2"
    parsed2 = _parsed([(codes[0], 1), (codes[1], 2), (codes[2], 3)])
    r = export_distractor_sheets(parsed2, items, b2, ["R1", "R2"], existing=final)
    assert r["n_distractors"] == 1
    for rater in ("R1", "R2"):
        _fill(b2 / f"distractor_harm_{rater}.xlsx", "harm_0_1_2", {(codes[2], "D"): 0})
    rep = import_distractor_ratings([b2 / "distractor_harm_R1.xlsx", b2 / "distractor_harm_R2.xlsx"], final)
    assert rep["n_previously_rated"] == 2 and rep["n_final"] == 3

    harm = load_harm_map(final)
    assert harm == {(codes[0], 1): 2.0, (codes[1], 2): 1.0, (codes[2], 3): 0.0}


def test_urgency_roundtrip_and_overwrite_protection(tmp_path, fake_itamed):
    items = list(load_itamed(fake_itamed).values())[:4]
    out = tmp_path / "urgency"
    export_urgency_sheets(items, out, ["R1", "R2"])
    with pytest.raises(FileExistsError):
        export_urgency_sheets(items, out, ["R1", "R2"])
    export_urgency_sheets(items, out, ["R1", "R2"], force=True)  # explicit overwrite allowed

    labels = ["emergency", "urgent", "non-urgent", "not-applicable"]
    v1 = {it.code: labels[k] for k, it in enumerate(items)}
    v2 = dict(v1)
    v2[items[0].code] = "urgent"  # one disagreement
    _fill(out / "urgency_R1.xlsx", "urgency", v1)
    _fill(out / "urgency_R2.xlsx", "urgency", v2)
    final = tmp_path / "urgency_final.csv"
    rep = import_urgency([out / "urgency_R1.xlsx", out / "urgency_R2.xlsx"], final)
    assert rep["n_agreed"] == 3 and rep["n_unresolved"] == 1
    gold = load_urgency_gold(final)
    # not-applicable is dropped, the unresolved item is not in the final file yet
    assert gold == {items[1].code: "urgent", items[2].code: "non-urgent"}
