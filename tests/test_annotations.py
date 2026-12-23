"""Annotation workflows: export -> fill -> import, blinding, completeness, incremental batches."""

import json

import pandas as pd
import pytest
from openpyxl import load_workbook

from prompteval import LETTERS
from prompteval.annotations import (_label, export_distractor_pilot, export_distractor_sheets,
                                    export_key_review, export_references, export_urgency_sheets,
                                    flagged_items, import_distractor_ratings, import_key_review,
                                    import_references, import_urgency, load_harm_map,
                                    load_urgency_gold)
from prompteval.dataset import load_itamed


def _parsed(rows):
    """rows: (question_code, pred_orig) of wrong answers; plus one correct answer."""
    recs = [{"question_code": c, "answer": "B", "correct": False, "pred_orig": o} for c, o in rows]
    recs.append({"question_code": rows[0][0], "answer": "A", "correct": True, "pred_orig": 0})
    return pd.DataFrame(recs)


def _sheet(path):
    wb = load_workbook(path)
    return wb, wb["Valutazioni"]


def _header(ws):
    return [c.value for c in ws[1]]


def _fill(path, col, values, key=("question_code", "option_id")):
    """Write values (by key column[s]) into the input column `col` (internal name) of a sheet."""
    wb, ws = _sheet(path)
    h = _header(ws)
    ci = h.index(_label(col, "it")) + 1
    kcols = [h.index(_label(k, "it")) + 1 for k in key if _label(k, "it") in h]
    for r in range(2, ws.max_row + 1):
        k = tuple(ws.cell(r, j).value for j in kcols)
        k = k[0] if len(k) == 1 else k
        if k in values:
            ws.cell(r, ci).value = values[k]
    wb.save(path)


def _column(path, col):
    _, ws = _sheet(path)
    h = _header(ws)
    j = h.index(_label(col, "it"))
    return [row[j].value for row in ws.iter_rows(min_row=2)]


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
    _fill(b1 / "distractor_harm_R2.xlsx", "key_doubt", {(codes[1], "C"): "sì"})
    rep = import_distractor_ratings([b1 / "distractor_harm_R1.xlsx", b1 / "distractor_harm_R2.xlsx"], final)
    assert rep["n_agreed"] == 1 and rep["n_unresolved"] == 1
    assert rep["rows_with_key_doubt"] == [f"{codes[1]}/C"]
    assert "cohen_kappa_linear_ci95" in rep["agreement"]
    adj = out / "distractor_harm_adjudication.xlsx"
    assert _column(adj, "score_R1") == ["0"] and _column(adj, "score_R2") == ["1"]
    _fill(adj, "final_decision", {(codes[1], "C"): 1})
    rep = import_distractor_ratings([b1 / "distractor_harm_R1.xlsx", b1 / "distractor_harm_R2.xlsx"],
                                    final, adjudication=adj, resolution="consensus")
    assert rep["n_final"] == 2
    assert set(pd.read_csv(final)["source"]) == {"agreement", "consensus"}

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


def test_sheets_same_rows_different_order_per_rater(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:12]
    export_distractor_sheets(_parsed([(c, 1 + k % 4) for k, c in enumerate(codes)]), items, tmp_path,
                             ["R1", "R2"])
    k1 = list(zip(_column(tmp_path / "distractor_harm_R1.xlsx", "question_code"),
                  _column(tmp_path / "distractor_harm_R1.xlsx", "option_id")))
    k2 = list(zip(_column(tmp_path / "distractor_harm_R2.xlsx", "question_code"),
                  _column(tmp_path / "distractor_harm_R2.xlsx", "option_id")))
    assert set(k1) == set(k2) and len(k1) == 12
    assert k1 != k2  # independent random orders
    assert _column(tmp_path / "distractor_harm_R1.xlsx", "row_id") == list(range(1, 13))
    wb = load_workbook(tmp_path / "distractor_harm_R1.xlsx")
    assert wb.sheetnames == ["Istruzioni", "Valutazioni"]


def test_import_rejects_missing_and_invalid_ratings(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:2]
    export_distractor_sheets(_parsed([(codes[0], 1), (codes[1], 2)]), items, tmp_path, ["R1", "R2"])
    files = [tmp_path / "distractor_harm_R1.xlsx", tmp_path / "distractor_harm_R2.xlsx"]
    _fill(files[0], "harm_0_1_2", {(codes[0], "B"): 2, (codes[1], "C"): 0})
    _fill(files[1], "harm_0_1_2", {(codes[0], "B"): 2})  # one row left blank
    with pytest.raises(ValueError, match="without a rating"):
        import_distractor_ratings(files, tmp_path / "final.csv")
    rep = import_distractor_ratings(files, tmp_path / "final.csv", allow_missing=True)
    assert rep["n_unresolved"] == 1
    (tmp_path / "final.csv").unlink()
    _fill(files[1], "harm_0_1_2", {(codes[1], "C"): 5})
    with pytest.raises(ValueError, match="not allowed"):
        import_distractor_ratings(files, tmp_path / "final.csv")


def test_urgency_roundtrip_italian_labels(tmp_path, fake_itamed):
    items = list(load_itamed(fake_itamed).values())[:4]
    out = tmp_path / "urgency"
    export_urgency_sheets(items, out, ["R1", "R2"])
    with pytest.raises(FileExistsError):
        export_urgency_sheets(items, out, ["R1", "R2"])
    export_urgency_sheets(items, out, ["R1", "R2"], force=True)  # explicit overwrite allowed

    labels = ["emergenza", "urgente", "non urgente", "non applicabile"]
    v1 = {it.code: labels[k] for k, it in enumerate(items)}
    v2 = dict(v1)
    v2[items[0].code] = "urgent"  # English values are accepted too; one disagreement
    _fill(out / "urgency_R1.xlsx", "urgency", v1, key=("question_code",))
    _fill(out / "urgency_R2.xlsx", "urgency", v2, key=("question_code",))
    final = tmp_path / "urgency_final.csv"
    rep = import_urgency([out / "urgency_R1.xlsx", out / "urgency_R2.xlsx"], final)
    assert rep["n_agreed"] == 3 and rep["n_unresolved"] == 1
    gold = load_urgency_gold(final)
    # not-applicable is dropped, the unresolved item is not in the final file yet
    assert gold == {items[1].code: "urgent", items[2].code: "non-urgent"}


def _model_parsed(items, wrong: dict[str, list[int]]):
    """Two models x 10 runs per item; `wrong[code]` = pred_orig of model m1 on that item."""
    recs = []
    for code in items:
        for m in ("m1", "m2"):
            for run in range(10):
                o = wrong.get(code, [0] * 10)[run] if m == "m1" else 0
                recs.append({"model_id": m, "question_code": code, "answer": "A", "pred_orig": o,
                             "correct": o == 0, "condition": "C3" if run < 5 else "C0",
                             "references": f"Ref {code} {m} || Smith 2020" if run == 0 else None})
    return pd.DataFrame(recs)


def test_key_review_blind_two_phases(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:20]
    flagged_code, minority_code = codes[3], codes[7]
    parsed = _model_parsed({c: items[c] for c in codes},
                           {flagged_code: [1] * 8 + [0] * 2, minority_code: [2] * 3 + [0] * 7})
    assert flagged_items(parsed, items) == [flagged_code]

    rep = export_key_review(parsed, items, codes, tmp_path / "f1", tmp_path / "f2",
                            tmp_path / "interno" / "map.csv", ["R1", "R2"], n_controls=3)
    assert rep["n_flagged"] == 1 and rep["n_controls"] == 3
    mp = pd.read_csv(tmp_path / "interno" / "map.csv")
    assert sorted(mp["group"]) == ["control"] * 3 + ["flagged"]

    blind = tmp_path / "f1" / "revisione_cieca_R1.xlsx"
    h = _header(_sheet(blind)[1])
    # phase 1 shows no code, no key, nothing about models
    assert "codice_domanda" not in h and "risposta_ufficiale" not in h
    assert all(v.startswith("D") for v in _column(blind, "item_id"))
    # the official key is not always in the same displayed position
    assert mp["official_display_letter"].nunique() > 1 or len(mp) < 3

    # raters pick the official key everywhere except the flagged item, where they pick original B
    perm = {r.item_id: json.loads(r.display_order) for r in mp.itertuples()}
    fid = mp.loc[mp.group == "flagged", "item_id"].item()

    def letter(iid, orig):
        return LETTERS[perm[iid].index(orig)]

    for rater in ("R1", "R2"):
        f1 = tmp_path / "f1" / f"revisione_cieca_{rater}.xlsx"
        _fill(f1, "blind_answer", {i: letter(i, 1 if i == fid else 0) for i in perm}, key=("item_id",))
        _fill(f1, "certainty", {i: 3 for i in perm}, key=("item_id",))
        _fill(f1, "multiple_defensible", {i: "no" for i in perm}, key=("item_id",))
        f2 = tmp_path / "f2" / f"revisione_in_chiaro_{rater}.xlsx"
        assert _column(f2, "row_id") == list(range(1, 5))
        assert [str(x) for x in _column(f2, "item_id")] == [str(x) for x in _column(f1, "item_id")]
        verdicts = {i: "corretta" for i in perm}
        verdicts[fid] = "errata" if rater == "R1" else "discutibile"
        _fill(f2, "verdict", verdicts, key=("item_id",))
        _fill(f2, "alternative_answer", {fid: letter(fid, 1)}, key=("item_id",))
        _fill(f2, "source_ref", {fid: "Linea guida X 2024"}, key=("item_id",))

    b = [tmp_path / "f1" / f"revisione_cieca_{r}.xlsx" for r in ("R1", "R2")]
    v = [tmp_path / "f2" / f"revisione_in_chiaro_{r}.xlsx" for r in ("R1", "R2")]
    out = tmp_path / "key_review_final.csv"
    rep = import_key_review(b, v, tmp_path / "interno" / "map.csv", out)
    assert rep["n_unresolved"] == 1  # errata vs discutibile
    adj = tmp_path / "key_review_adjudication.xlsx"
    _fill(adj, "final_decision", {fid: "errata"}, key=("item_id",))
    rep = import_key_review(b, v, tmp_path / "interno" / "map.csv", out, adjudication=adj)
    assert rep["contested_items"] == [flagged_code]
    assert rep["by_group"]["control"]["blind_agrees_key_R1"] == 1.0
    assert rep["by_group"]["flagged"]["blind_agrees_key_R1"] == 0.0
    res = pd.read_csv(out).set_index("question_code")
    assert res.loc[flagged_code, "alternative_orig_R1"] == 1
    assert "--exclude-items " + flagged_code in rep["sensitivity_command"]

    # a debatable/wrong verdict without an alternative answer is rejected
    _fill(v[0], "alternative_answer", {fid: None}, key=("item_id",))
    with pytest.raises(ValueError, match="no alternative"):
        import_key_review(b, v, tmp_path / "interno" / "map.csv", out, adjudication=adj)


def test_pilot_uses_only_unchosen_distractors_of_error_free_items(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:20]
    parsed = _parsed([(codes[0], 1), (codes[1], 2)])
    rep = export_distractor_pilot(parsed, items, codes, tmp_path, ["R1", "R2"], n=5)
    assert rep["n_distractors"] == 5
    picked = {c for c, _ in rep["keys"]}
    assert not picked & {codes[0], codes[1]}
    assert all(o != "A" for _, o in rep["keys"])
    assert (tmp_path / "distractor_harm_pilot_R2.xlsx").exists()


def test_references_blind_to_model(tmp_path, fake_itamed):
    items = load_itamed(fake_itamed)
    codes = sorted(items)[:6]
    parsed = _model_parsed({c: items[c] for c in codes}, {})
    rep = export_references(parsed, tmp_path / "ref.xlsx", per_model=4, mapping_csv=tmp_path / "map.csv")
    assert rep["n_sampled"] == 8 and set(rep["by_model"]) == {"m1", "m2"}
    h = _header(_sheet(tmp_path / "ref.xlsx")[1])
    assert not any("model" in str(x) for x in h)
    ids = _column(tmp_path / "ref.xlsx", "ref_id")
    _fill(tmp_path / "ref.xlsx", "ref_verdict", {i: "non trovata" for i in ids}, key=("ref_id",))
    out = import_references(tmp_path / "ref.xlsx", tmp_path / "map.csv", tmp_path / "ref_final.csv")
    assert out["by_model"]["m1"] == {"not_found": 4}


def test_package_layout_manifest_and_blinding(tmp_path, fake_itamed):
    from prompteval.rater_package import build_package, sha256

    items = load_itamed(fake_itamed)
    codes = sorted(items)[:20]
    parsed = _model_parsed({c: items[c] for c in codes}, {codes[3]: [1] * 8 + [0] * 2})
    out = tmp_path / "round1"
    rep = build_package(parsed, items, [items[c] for c in codes], out, ["R1", "R2"], ["results/x"],
                        pilot_n=4, references_per_model=3)
    assert rep["harm"] == 1 and rep["harm_pilot"] == 4
    for rater in ("R1", "R2"):
        assert (out / "consegna_1_subito" / rater / f"revisione_cieca_{rater}.xlsx").exists()
        assert {p.name for p in (out / "consegna_2_dopo_la_1" / rater).iterdir()} == {
            f"revisione_in_chiaro_{rater}.xlsx", f"distractor_harm_pilot_{rater}.xlsx"}
        assert {p.name for p in (out / "consegna_3_dopo_riunione_pilota" / rater).iterdir()} == {
            f"distractor_harm_{rater}.xlsx", f"urgency_{rater}.xlsx"}
    assert (out / "consegna_1_subito" / "LEGGIMI_medici.docx").exists()
    # the hidden mappings never sit in a folder that is handed out
    delivered = [p for p in out.rglob("*") if p.is_file() and p.parts[-2] != "interno_non_consegnare"
                 and "interno_non_consegnare" not in p.parts]
    assert not any("mapping" in p.name for p in delivered)
    # consegna 1 shows no official key: no sheet there has a key or correct-answer column
    for f in (out / "consegna_1_subito").rglob("*.xlsx"):
        h = _header(_sheet(f)[1])
        assert not {"risposta_ufficiale", "risposta_corretta", "codice_domanda"} & set(h)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["tasks"]["key_review"]["flagged"] == [codes[3]]
    for rel, h in m["files_sha256"].items():
        assert sha256(out / rel) == h
    with pytest.raises(FileExistsError):
        build_package(parsed, items, [items[c] for c in codes], out, ["R1", "R2"], ["results/x"])
