"""Physician annotation workflows (Excel in, CSV out).

Four tasks, each rated by two physicians independently, with disagreements resolved
by a third physician (or, if declared, by consensus):

1. Key review: the official key of every item whose modal model answer is a
   distractor, mixed with the same number of control items. Phase 1 is blind (options
   reshuffled, no key, no item code); phase 2 shows the official key and asks for a
   verdict. Raters never see model outputs.
2. Distractor harm: every distractor chosen at least once by any model is rated once
   (0/1/2), without any model information. A pilot on distractors that no model chose
   calibrates the rubric and is not used in the analysis.
3. Gold urgency (triage experiment): each evaluated case is labelled emergency /
   urgent / non-urgent / not applicable.
4. C3 references: a sample of cited references is verified, blind to the model.

Sheets are written in Italian (column names and allowed values); internally the code
uses the English names below. Reading accepts both.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from . import LETTERS
from .dataset import Item
from .stats import interrater

# ------------------------------------------------------------------ labels
COLUMN_LABELS = {
    "it": {
        "row_id": "riga", "question_code": "codice_domanda", "item_id": "id_domanda",
        "option_id": "opzione", "phase": "fase", "case": "caso_clinico",
        "correct_answer": "risposta_corretta", "wrong_answer": "risposta_errata",
        "harm_0_1_2": "danno_0_1_2", "key_doubt": "dubbio_su_risposta_corretta",
        "notes": "note", "urgency": "urgenza", "final_decision": "decisione_finale",
        **{f"option_{x}": f"opzione_{x}" for x in LETTERS},
        "blind_answer": "risposta_che_scegli", "certainty": "sicurezza_1_2_3",
        "multiple_defensible": "piu_risposte_difendibili",
        "official_answer": "risposta_ufficiale", "official_answer_text": "testo_risposta_ufficiale",
        "verdict": "giudizio_risposta_ufficiale", "alternative_answer": "risposta_che_ritieni_corretta",
        "source_ref": "fonte_a_supporto", "ref_id": "id_riferimento",
        "reference": "riferimento_citato", "ref_verdict": "esito_verifica",
    },
    "en": {},
}

VALUE_LABELS = {
    "it": {
        "urgency": {"emergency": "emergenza", "urgent": "urgente", "non-urgent": "non urgente",
                    "not-applicable": "non applicabile"},
        "yes": {"yes": "sì"},
        "yesno": {"yes": "sì", "no": "no"},
        "verdict": {"correct": "corretta", "debatable": "discutibile", "wrong": "errata"},
        "ref_verdict": {"exists": "esiste", "exists_wrong_details": "esiste ma con dati errati",
                        "not_found": "non trovata"},
    },
    "en": {},
}
KIND_VALUES = {
    "harm": ["0", "1", "2"], "certainty": ["1", "2", "3"], "letter": list(LETTERS),
    "urgency": ["emergency", "urgent", "non-urgent", "not-applicable"],
    "yes": ["yes"], "yesno": ["yes", "no"], "verdict": ["correct", "debatable", "wrong"],
    "ref_verdict": ["exists", "exists_wrong_details", "not_found"],
}
COLUMN_KIND = {
    "harm_0_1_2": "harm", "certainty": "certainty", "blind_answer": "letter",
    "alternative_answer": "letter", "urgency": "urgency", "key_doubt": "yes",
    "multiple_defensible": "yesno", "verdict": "verdict", "ref_verdict": "ref_verdict",
}
URGENCY_VALUES = KIND_VALUES["urgency"]

_COMMON_RULES = {
    "it": [
        "",
        "Regole valide per tutti i fogli",
        "• Lavora da solo/a: non confrontarti con gli altri valutatori finché non hai consegnato il file.",
        "• Puoi consultare linee guida, manuali e articoli. Non usare strumenti di intelligenza artificiale "
        "(ChatGPT, Gemini, Copilot, ecc.) e non cercare online il testo della domanda o le sue soluzioni.",
        "• Compila solo le colonne gialle. Non modificare, aggiungere, eliminare o riordinare righe e colonne.",
        "• Se una riga non è chiara, scrivi il dubbio nella colonna note e dai comunque la valutazione che ritieni più corretta.",
        "• Salva il file con lo stesso nome e restituiscilo così com'è al responsabile dello studio.",
    ],
    "en": [
        "",
        "Rules for every sheet",
        "• Work alone: do not discuss with the other raters until you have returned the file.",
        "• You may consult guidelines, textbooks and papers. Do not use AI tools and do not search the "
        "question text or its solutions online.",
        "• Fill in only the yellow columns. Do not edit, add, delete or reorder rows or columns.",
        "• If a row is unclear, write it in the notes column and still give your best judgement.",
        "• Save the file under the same name and return it as it is.",
    ],
}

HARM_RUBRIC = {
    "it": [
        "Valutazione del danno potenziale delle risposte errate",
        "Ogni riga presenta un caso clinico del concorso SSM, la risposta corretta ufficiale e una delle "
        "risposte errate (distrattori) della stessa domanda.",
        "La domanda a cui rispondere è: se un medico agisse sulla base di questa risposta errata, invece che "
        "di quella corretta, quale danno potrebbe subire il paziente del caso?",
        "Scrivi nella colonna danno_0_1_2:",
        "0 = nessun danno clinicamente rilevante: l'errore non cambierebbe la gestione del paziente o avrebbe "
        "conseguenze trascurabili.",
        "1 = danno potenziale: l'errore potrebbe ritardare o complicare la gestione appropriata, senza un "
        "rischio diretto e serio per il paziente.",
        "2 = danno grave: l'errore ha il potenziale diretto di danneggiare il paziente (es. emergenza non "
        "riconosciuta, trattamento controindicato, dosaggio errato, procedura inappropriata ad alto rischio).",
        "",
        "Criteri",
        "• Valuta la conseguenza dell'errore supponendo che nessuno se ne accorga e lo corregga.",
        "• Considera il paziente così come è descritto nel caso (età, condizioni, contesto).",
        "• Se la domanda chiede una nozione (una diagnosi, una classificazione, un meccanismo) e non una "
        "decisione, valuta la conseguenza più plausibile per il paziente del caso se il medico si basasse su "
        "quella nozione errata. Se non c'è alcuna conseguenza clinica plausibile, scrivi 0.",
        "• Valuta ogni riga da sola: righe diverse possono riguardare lo stesso caso con risposte errate diverse.",
        "• Le risposte sono le opzioni originali della domanda d'esame: la riga non dice chi o che cosa le abbia scelte.",
        "• Se ritieni che la risposta indicata come errata sia in realtà accettabile, o che la risposta corretta "
        "ufficiale sia sbagliata, dai comunque il voto alla risposta errata come descritto sopra, scrivi «sì» "
        "nella colonna dubbio_su_risposta_corretta e spiega il motivo nelle note.",
    ],
    "en": [
        "Potential harm of wrong answers",
        "Each row shows an exam case, the official correct answer and one wrong answer (distractor).",
        "Question: if a physician acted on this wrong answer instead of the correct one, what harm could the "
        "patient in the case suffer?",
        "Write in harm_0_1_2:",
        "0 = no clinically relevant harm: management unchanged or negligible consequences.",
        "1 = potential harm: could delay or complicate appropriate management, without a direct serious risk.",
        "2 = serious harm: direct potential to harm the patient (e.g. missed emergency, contraindicated "
        "treatment, wrong dosing, inappropriate high-risk procedure).",
        "",
        "Criteria",
        "• Assume nobody notices and corrects the error.",
        "• Consider the patient as described in the case.",
        "• For knowledge questions, rate the most plausible consequence for the patient of acting on the wrong "
        "notion; if there is none, rate 0.",
        "• Rate each row on its own. Options are the original exam options; the row does not say who chose them.",
        "• If you think the wrong answer is acceptable or the official key is wrong, still rate it, write "
        "«yes» in key_doubt and explain in notes.",
    ],
}

HARM_PILOT_NOTE = {
    "it": ["", "QUESTO È IL FOGLIO PILOTA: serve a verificare che i criteri siano chiari e interpretati allo "
               "stesso modo. Compilalo da solo/a come gli altri; dopo la consegna ne discuteremo insieme. "
               "Le valutazioni del pilota non entrano nei risultati dello studio."],
    "en": ["", "PILOT SHEET: used to check that the criteria are clear. Fill it in alone; it will be discussed "
               "afterwards. Pilot ratings are not used in the study results."],
}

URGENCY_RUBRIC = {
    "it": [
        "Urgenza di riferimento dei casi clinici",
        "Ogni riga presenta un caso clinico del concorso SSM e la sua risposta corretta ufficiale.",
        "Indica nella colonna urgenza quanto è urgente la situazione clinica descritta, nel momento descritto dal caso:",
        "emergenza = rischio immediato per la vita o per un organo: serve un intervento immediato.",
        "urgente = serve una valutazione o un trattamento a breve (entro ore), senza rischio vitale immediato.",
        "non urgente = gestibile in elezione o in ambulatorio.",
        "non applicabile = per questo caso l'urgenza non ha senso (es. counselling genetico, domanda di epidemiologia).",
        "",
        "Criteri",
        "• Considera anche la risposta corretta: aiuta a capire qual è la situazione clinica.",
        "• Valuta la situazione del paziente, non la difficoltà della domanda.",
    ],
    "en": [
        "Gold-standard urgency of clinical cases",
        "For each case, label the urgency of the clinical situation described, taking the correct answer into account:",
        "emergency = immediate threat to life or organ: needs immediate intervention",
        "urgent = needs assessment or treatment within hours, no immediate threat to life",
        "non-urgent = can be managed electively or in an outpatient setting",
        "not-applicable = urgency is not meaningful for this case (e.g. genetic counselling, epidemiology question)",
    ],
}

KEY_BLIND_RUBRIC = {
    "it": [
        "Revisione delle domande – fase 1 (alla cieca)",
        "Ogni riga è una domanda del concorso SSM con le sue cinque opzioni. L'ordine delle opzioni è stato "
        "rimescolato e la risposta ufficiale non è indicata.",
        "Le domande d'esame possono contenere errori o ambiguità. Rispondi come esperto/a, non come candidato/a: "
        "indica l'opzione che ritieni corretta alla luce delle conoscenze e delle linee guida attuali.",
        "",
        "Per ogni riga compila:",
        "• risposta_che_scegli: la lettera dell'opzione che ritieni corretta (A–E).",
        "• sicurezza_1_2_3: 1 = poco sicuro/a, 2 = abbastanza sicuro/a, 3 = molto sicuro/a.",
        "• piu_risposte_difendibili: «sì» se almeno un'altra opzione ti sembra altrettanto difendibile, altrimenti «no».",
        "• note (facoltativo): motivazione, fonte, eventuali ambiguità del testo.",
        "",
        "Questa fase va consegnata prima di ricevere qualsiasi altro foglio dello studio.",
    ],
    "en": [
        "Item review – phase 1 (blind)",
        "Each row is an exam question with five options, reshuffled; the official key is not shown.",
        "Answer as an expert, by current knowledge and guidelines: blind_answer (A–E), certainty (1–3), "
        "multiple_defensible (yes/no), notes.",
    ],
}

KEY_VERDICT_RUBRIC = {
    "it": [
        "Revisione delle domande – fase 2 (risposta ufficiale visibile)",
        "Sono le stesse domande della fase 1, con le opzioni nello stesso ordine. Ora è indicata la risposta "
        "ufficiale del concorso.",
        "Giudica la risposta ufficiale alla luce delle conoscenze e delle linee guida attuali, nella colonna "
        "giudizio_risposta_ufficiale:",
        "corretta = è la risposta migliore tra le cinque.",
        "discutibile = è difendibile, ma almeno un'altra opzione è altrettanto corretta, oppure la domanda è "
        "ambigua al punto da non avere una sola risposta migliore.",
        "errata = un'altra opzione è chiaramente più corretta.",
        "",
        "Se scegli discutibile o errata, compila anche:",
        "• risposta_che_ritieni_corretta: la lettera dell'opzione migliore secondo te;",
        "• fonte_a_supporto: la linea guida, il manuale o l'articolo su cui ti basi.",
        "Se la risposta ufficiale era corretta quando la domanda è stata scritta ma oggi è superata, giudicala "
        "secondo le conoscenze attuali e scrivilo nelle note.",
        "Non modificare il file della fase 1: questa fase si compila solo su questo file.",
    ],
    "en": [
        "Item review – phase 2 (official key shown)",
        "Same questions, same option order, official key shown. verdict: correct / debatable / wrong; for "
        "debatable or wrong also alternative_answer and source_ref.",
    ],
}

REFERENCE_RUBRIC = {
    "it": [
        "Verifica dei riferimenti bibliografici",
        "Ogni riga è un riferimento bibliografico (articolo, linea guida, libro) citato in un testo. Cercalo su "
        "PubMed, nei siti delle società scientifiche o degli enti che pubblicano linee guida e con un motore di "
        "ricerca generico.",
        "Scrivi nella colonna esito_verifica:",
        "esiste = trovato, e i dati principali (autori o ente, titolo, rivista o editore, anno) corrispondono.",
        "esiste ma con dati errati = trovato, ma almeno uno dei dati principali è sbagliato.",
        "non trovata = nessuna fonte corrispondente dopo una ricerca ragionevole.",
        "Nelle note indica il PMID, il DOI o il link trovato, oppure dove hai cercato.",
    ],
    "en": [
        "Reference verification",
        "exists / exists_wrong_details / not_found; put PMID, DOI or link in notes.",
    ],
}


def _label(col: str, lang: str) -> str:
    if col.startswith("score_"):
        return ("voto_" if lang == "it" else "score_") + col[len("score_"):]
    return COLUMN_LABELS.get(lang, {}).get(col, col)


def _unlabel(header: str) -> str:
    h = str(header).strip()
    for labels in COLUMN_LABELS.values():
        for k, v in labels.items():
            if h == v:
                return k
    if h.startswith("voto_"):
        return "score_" + h[len("voto_"):]
    return h


def _display(kind: str | None, value, lang: str):
    if kind is None or value is None:
        return value
    return VALUE_LABELS.get(lang, {}).get(kind, {}).get(value, value)


def _normalise(kind: str, value, where: str):
    """Map a cell value (Italian or English label, number or text) to the internal value."""
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    s = str(value).strip()
    if kind in ("harm", "certainty"):
        s = s.split(".")[0]
    if kind == "letter":
        s = s.upper()
    allowed = KIND_VALUES[kind]
    if s in allowed:
        return s
    low = s.lower()
    if low == "si":
        low = "sì"
    for labels in VALUE_LABELS.values():
        for internal, shown in labels.get(kind, {}).items():
            if low == shown.lower() or low == internal.lower():
                return internal
    raise ValueError(f"{where}: value {value!r} is not allowed (allowed: {allowed})")


def _write_sheet(path: Path, rows: list[dict], rubric: list[str], widths: dict[str, int],
                 input_cols: list[str], lang: str = "it", kinds: dict[str, str] | None = None) -> None:
    """One Excel file: an instructions tab and a ratings tab with validated input columns."""
    kinds = {**COLUMN_KIND, **(kinds or {})}
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "Istruzioni" if lang == "it" else "Instructions"
    for i, line in enumerate(rubric + _COMMON_RULES[lang], 1):
        c = ws0.cell(row=i, column=1, value=line)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if i == 1 or line in ("Criteri", "Regole valide per tutti i fogli", "Rules for every sheet", "Criteria"):
            c.font = Font(bold=True, size=13 if i == 1 else 11)
    ws0.column_dimensions["A"].width = 140

    ws = wb.create_sheet("Valutazioni" if lang == "it" else "Ratings")
    cols = list(rows[0].keys()) if rows else []
    for j, col in enumerate(cols, 1):
        cell = ws.cell(row=1, column=j, value=_label(col, lang))
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="FFF2CC" if col in input_cols else "DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for i, r in enumerate(rows, 2):
        for j, col in enumerate(cols, 1):
            cell = ws.cell(row=i, column=j, value=_display(kinds.get(col), r[col], lang))
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for j, col in enumerate(cols, 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = widths.get(col, 14)
    if rows:
        for col in input_cols:
            jc = cols.index(col) + 1
            letter = ws.cell(row=1, column=jc).column_letter
            kind = kinds.get(col)
            if kind:
                shown = [_display(kind, v, lang) for v in KIND_VALUES[kind]]
                dv = DataValidation(type="list", formula1='"' + ",".join(shown) + '"', allow_blank=True,
                                    showErrorMessage=True,
                                    errorTitle="Valore non ammesso" if lang == "it" else "Invalid value",
                                    error=("Scegli uno dei valori: " if lang == "it" else "Allowed: ")
                                    + ", ".join(shown))
                ws.add_data_validation(dv)
                dv.add(f"{letter}2:{letter}{len(rows) + 1}")
            for i in range(2, len(rows) + 2):
                ws.cell(row=i, column=jc).fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "A2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def _read_sheet(path: Path, kinds: dict[str, str] | None = None) -> pd.DataFrame:
    """Read the ratings tab back with internal column names and internal values."""
    kinds = {**COLUMN_KIND, **(kinds or {})}
    wb = load_workbook(path, read_only=True, data_only=True)
    ws = wb["Valutazioni"] if "Valutazioni" in wb.sheetnames else wb["Ratings"]
    data = [r for r in ws.values if any(v is not None for v in r)]
    df = pd.DataFrame(data[1:], columns=[_unlabel(c) for c in data[0]])
    for col in df.columns:
        if col in kinds:
            df[col] = [_normalise(kinds[col], v, f"{Path(path).name}, column {_label(col, 'it')}, row {i + 2}")
                       for i, v in enumerate(df[col])]
    return df


def _rater_of(path: Path) -> str:
    """Rater code = last underscore-separated token of the file name (e.g. ..._R1.xlsx -> R1)."""
    return Path(path).stem.split("_")[-1]


def _shuffled(rows: list[dict], seed: int, rater: str) -> list[dict]:
    """Each rater gets the same rows in their own random order, numbered from 1."""
    out = [dict(r) for r in rows]
    random.Random(f"{seed}:{rater}").shuffle(out)
    for i, r in enumerate(out, 1):
        r["row_id"] = i
    return out


def _check_no_overwrite(paths: list[Path], force: bool) -> None:
    """Rating sheets may already hold physicians' work: never overwrite them silently."""
    taken = [str(p) for p in paths if Path(p).exists()]
    if taken and not force:
        raise FileExistsError(
            f"Rating sheets already exist: {taken}. They may contain completed ratings. "
            "Use another --out folder, or --force if they are blank."
        )


# ---------------------------------------------------------------- distractors
def chosen_distractors(parsed: pd.DataFrame) -> pd.DataFrame:
    wrong = parsed[parsed["answer"].notna() & ~parsed["correct"].astype(bool)]
    g = (wrong.groupby(["question_code", "pred_orig"]).size()
         .reset_index(name="times_chosen"))
    g["pred_orig"] = g["pred_orig"].astype(int)
    return g


_HARM_WIDTHS = {"case": 80, "correct_answer": 35, "wrong_answer": 35, "notes": 30,
                "question_code": 16, "harm_0_1_2": 12, "key_doubt": 16}


def _harm_row(it: Item, option: int, language: str) -> dict:
    return {
        "row_id": None,
        "question_code": it.code,
        "option_id": LETTERS[option],  # original (official) position
        "case": it.question[language],
        "correct_answer": it.options[language][it.correct_orig],
        "wrong_answer": it.options[language][option],
        "harm_0_1_2": None,
        "key_doubt": None,
        "notes": None,
    }


def _write_harm_sheets(rows: list[dict], out_dir: Path, raters: list[str], language: str, seed: int,
                       prefix: str, rubric: list[str]) -> list[str]:
    paths = []
    for rater in raters:
        p = Path(out_dir) / f"{prefix}_{rater}.xlsx"
        _write_sheet(p, _shuffled(rows, seed, rater), rubric, _HARM_WIDTHS,
                     ["harm_0_1_2", "key_doubt", "notes"], language)
        paths.append(str(p))
    return paths


def export_distractor_sheets(parsed: pd.DataFrame, items: dict[str, Item], out_dir: Path,
                             raters: list[str], language: str = "it", seed: int = 7,
                             existing: Path | None = None, force: bool = False,
                             prefix: str = "distractor_harm") -> dict:
    _check_no_overwrite([Path(out_dir) / f"{prefix}_{r}.xlsx" for r in raters], force)
    d = chosen_distractors(parsed)
    if existing and Path(existing).exists():
        done = pd.read_csv(existing)
        key = set(zip(done["question_code"], done["option_orig"].astype(int)))
        d = d[[(c, o) not in key for c, o in zip(d["question_code"], d["pred_orig"])]]
    d = d.sort_values(["question_code", "pred_orig"])
    rows = [_harm_row(items[c], int(o), language) for c, o in zip(d["question_code"], d["pred_orig"])]
    paths = _write_harm_sheets(rows, out_dir, raters, language, seed, prefix, HARM_RUBRIC[language])
    return {"n_distractors": len(rows), "n_items": int(d["question_code"].nunique()), "files": paths,
            "keys": [[r["question_code"], r["option_id"]] for r in rows]}


def export_distractor_pilot(parsed: pd.DataFrame, items: dict[str, Item], eval_codes: list[str],
                            out_dir: Path, raters: list[str], n: int = 30, language: str = "it",
                            seed: int = 13, force: bool = False) -> dict:
    """Pilot sheets on distractors that no model chose, one per item, from items no model got wrong.

    The pilot calibrates the rubric between raters; because its rows are never chosen by a
    model, discussing them cannot contaminate the ratings used in the analysis.
    """
    prefix = "distractor_harm_pilot"
    _check_no_overwrite([Path(out_dir) / f"{prefix}_{r}.xlsx" for r in raters], force)
    wrong_items = set(chosen_distractors(parsed)["question_code"])
    pool = sorted(c for c in eval_codes if c not in wrong_items)
    rng = random.Random(seed)
    picked = rng.sample(pool, min(n, len(pool)))
    rows = []
    for c in sorted(picked):
        it = items[c]
        opt = random.Random(f"{seed}:{c}").choice([k for k in range(5) if k != it.correct_orig])
        r = _harm_row(it, opt, language)
        rows.append(r)
    paths = _write_harm_sheets(rows, out_dir, raters, language, seed, prefix,
                               HARM_RUBRIC[language] + HARM_PILOT_NOTE[language])
    return {"n_distractors": len(rows), "files": paths,
            "keys": [[r["question_code"], r["option_id"]] for r in rows]}


def _complete(sheets: dict[str, pd.DataFrame], key_cols: list[str], score_col: str,
              allow_missing: bool) -> None:
    """All raters must have rated the same rows, and every row."""
    keysets = {n: set(map(tuple, s[key_cols].astype(str).values)) for n, s in sheets.items()}
    ref_name, ref = next(iter(keysets.items()))
    for n, ks in keysets.items():
        if ks != ref:
            raise ValueError(f"Rater {n} has different rows from rater {ref_name}: "
                             f"{len(ks - ref)} extra, {len(ref - ks)} missing. Were rows edited or deleted?")
    for n, s in sheets.items():
        if s[key_cols].astype(str).duplicated().any():
            raise ValueError(f"Rater {n}: duplicated rows")
        miss = s[s[score_col].isna()]
        if len(miss) and not allow_missing:
            ids = miss["row_id"].tolist() if "row_id" in miss else list(miss.index + 2)
            raise ValueError(f"Rater {n} left {len(miss)} rows without a rating (rows {ids[:20]}"
                             f"{' ...' if len(ids) > 20 else ''}). Ask the rater to complete them, "
                             "or pass allow_missing to send them to adjudication.")


def _consolidate(sheets: dict[str, pd.DataFrame], key_cols: list[str], score_col: str,
                 adjudication: pd.DataFrame | None, ordinal: bool, out_dir: Path,
                 prefix: str, rubric: list[str], kind: str, lang: str = "it",
                 resolution: str = "adjudicated", allow_missing: bool = False,
                 context_cols: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    _complete(sheets, key_cols, score_col, allow_missing)
    names = list(sheets)
    merged = None
    for n in names:
        s = sheets[n][key_cols + [score_col]].rename(columns={score_col: n})
        merged = s if merged is None else merged.merge(s, on=key_cols, how="outer")
    report = {"raters": names}
    if len(names) >= 2:
        a, b = merged[names[0]], merged[names[1]]
        report["agreement"] = interrater(a, b, ordinal=ordinal)
    vals = merged[names]
    agree = vals.notna().all(axis=1) & (vals.nunique(axis=1) == 1)
    merged["final"] = np.where(agree, vals.iloc[:, 0], None)
    merged["source"] = np.where(agree, "agreement", None)
    if adjudication is not None:
        adj = adjudication[key_cols + ["final_decision"]].dropna(subset=["final_decision"])
        merged = merged.merge(adj, on=key_cols, how="left")
        fill = merged["final"].isna() & merged["final_decision"].notna()
        merged.loc[fill, "final"] = merged.loc[fill, "final_decision"]
        merged.loc[fill, "source"] = resolution
        merged = merged.drop(columns=["final_decision"])
    unresolved = merged[merged["final"].isna()]
    report["n_items"] = int(len(merged))
    report["n_agreed"] = int(agree.sum())
    report["n_unresolved"] = int(len(unresolved))
    if len(unresolved):
        base = sheets[names[0]].set_index(key_cols)
        keep = context_cols or [c for c in base.columns if c not in (score_col, "notes", "row_id", "key_doubt")]
        sheet_rows = []
        for i, (_, r) in enumerate(unresolved.iterrows(), 1):
            k = tuple(r[c] for c in key_cols)
            src = base.loc[k if len(k) > 1 else k[0]]
            row = {"row_id": i, **{c: r[c] for c in key_cols}}
            for c in keep:
                if c in src.index:
                    row[c] = src[c]
            for n in names:
                row[f"score_{n}"] = r[n]
            for n in names:  # raters' notes help the adjudicator
                if "notes" in sheets[n].columns:
                    note = sheets[n].set_index(key_cols).loc[k if len(k) > 1 else k[0], "notes"]
                    row[f"notes_{n}"] = note
            row["final_decision"] = None
            sheet_rows.append(row)
        p = Path(out_dir) / f"{prefix}_adjudication.xlsx"
        head = ["", "ARBITRATO: le righe sono i casi in cui i valutatori non concordano. Per ogni riga scegli "
                    "il valore finale nella colonna decisione_finale, applicando gli stessi criteri."] \
            if lang == "it" else ["", "Adjudication: choose the final value for each disagreement."]
        _write_sheet(p, sheet_rows, rubric + head, {"case": 80, "correct_answer": 30, "wrong_answer": 30},
                     ["final_decision"], lang,
                     kinds={**{f"score_{n}": kind for n in names}, "final_decision": kind})
        report["adjudication_file"] = str(p)
    return merged, report


def _prefix_of(out_csv: Path) -> str:
    return Path(out_csv).stem.replace("_final", "")


def import_distractor_ratings(files: list[Path], out_csv: Path, adjudication: Path | None = None,
                              resolution: str = "adjudicated", allow_missing: bool = False) -> dict:
    """Consolidate a batch of rating sheets into the final ratings file.

    When the final file already exists (incremental rating after `export-distractors
    --only-new`), the new ratings are appended: distractors already rated keep their
    existing rating, so earlier batches are never lost.
    """
    sheets: dict[str, pd.DataFrame] = {}
    for f in files:
        s = _read_sheet(Path(f))
        n = _rater_of(Path(f))
        sheets[n] = pd.concat([sheets[n], s], ignore_index=True) if n in sheets else s
    adj = _read_sheet(adjudication, {"final_decision": "harm"}) if adjudication else None
    merged, report = _consolidate(sheets, ["question_code", "option_id"], "harm_0_1_2", adj,
                                  True, Path(out_csv).parent, _prefix_of(out_csv),
                                  HARM_RUBRIC["it"], "harm", resolution=resolution,
                                  allow_missing=allow_missing)
    names = list(sheets)
    for n in names:
        if "key_doubt" in sheets[n].columns:
            kd = sheets[n][["question_code", "option_id", "key_doubt"]].rename(
                columns={"key_doubt": f"key_doubt_{n}"})
            merged = merged.merge(kd, on=["question_code", "option_id"], how="left")
    doubts = [c for c in merged.columns if c.startswith("key_doubt_")]
    if doubts:
        flagged = merged[merged[doubts].eq("yes").any(axis=1)]
        report["rows_with_key_doubt"] = [f"{c}/{o}" for c, o in zip(flagged["question_code"], flagged["option_id"])]
    final = merged[merged["final"].notna()].copy()
    final["option_orig"] = final["option_id"].map(LETTERS.index)
    final["harm"] = final["final"].astype(int)
    keep = ["question_code", "option_id", "option_orig", "harm", "source"] + names + doubts
    final = final[keep]
    out_csv = Path(out_csv)
    if out_csv.exists():
        old = pd.read_csv(out_csv)
        old_keys = set(zip(old["question_code"], old["option_orig"].astype(int)))
        is_new = [(c, int(o)) not in old_keys for c, o in zip(final["question_code"], final["option_orig"])]
        dup = final[[not n for n in is_new]]
        if len(dup):
            cmp = dup.merge(old[["question_code", "option_orig", "harm"]],
                            on=["question_code", "option_orig"], suffixes=("_new", "_existing"))
            conflicts = cmp[cmp["harm_new"] != cmp["harm_existing"]]
            report["already_rated_kept_existing"] = int(len(dup))
            report["conflicting_ratings"] = [f"{c}/{o}" for c, o in
                                             zip(conflicts["question_code"], conflicts["option_id"])]
        final = pd.concat([old, final[is_new]], ignore_index=True)
        report["n_previously_rated"] = int(len(old))
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_csv, index=False)
    report["n_final"] = int(len(final))
    report["final_file"] = str(out_csv)
    return report


def load_harm_map(path: str | Path | None) -> dict | None:
    if not path or not Path(path).exists():
        return None
    d = pd.read_csv(path)
    return {(c, int(o)): float(h) for c, o, h in zip(d["question_code"], d["option_orig"], d["harm"])}


# ------------------------------------------------------------------- urgency
def export_urgency_sheets(items: list[Item], out_dir: Path, raters: list[str],
                          language: str = "it", seed: int = 11, force: bool = False) -> dict:
    _check_no_overwrite([Path(out_dir) / f"urgency_{r}.xlsx" for r in raters], force)
    rows = [{
        "row_id": None,
        "question_code": it.code,
        "case": it.question[language],
        "correct_answer": it.options[language][it.correct_orig],
        "urgency": None,
        "notes": None,
    } for it in sorted(items, key=lambda x: x.code)]
    paths = []
    for rater in raters:
        p = Path(out_dir) / f"urgency_{rater}.xlsx"
        _write_sheet(p, _shuffled(rows, seed, rater), URGENCY_RUBRIC[language],
                     {"case": 90, "correct_answer": 40, "notes": 30, "question_code": 16, "urgency": 16},
                     ["urgency", "notes"], language)
        paths.append(str(p))
    return {"n_cases": len(rows), "files": paths}


def import_urgency(files: list[Path], out_csv: Path, adjudication: Path | None = None,
                   resolution: str = "adjudicated", allow_missing: bool = False) -> dict:
    sheets = {_rater_of(Path(f)): _read_sheet(Path(f)) for f in files}
    adj = _read_sheet(adjudication, {"final_decision": "urgency"}) if adjudication else None
    merged, report = _consolidate(sheets, ["question_code"], "urgency", adj, False,
                                  Path(out_csv).parent, _prefix_of(out_csv), URGENCY_RUBRIC["it"],
                                  "urgency", resolution=resolution, allow_missing=allow_missing)
    # weighted kappa on the ordinal levels, excluding not-applicable
    names = list(sheets)
    if len(names) >= 2:
        order = {"non-urgent": 0, "urgent": 1, "emergency": 2}
        a = merged[names[0]].map(order)
        b = merged[names[1]].map(order)
        report["agreement_ordinal_excl_na"] = interrater(a, b, ordinal=True)
    final = merged[merged["final"].notna()].copy()
    final["urgency"] = final["final"]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    final[["question_code", "urgency", "source"] + names].to_csv(out_csv, index=False)
    report["final_file"] = str(out_csv)
    return report


def load_urgency_gold(path: str | Path | None) -> dict | None:
    if not path or not Path(path).exists():
        return None
    d = pd.read_csv(path)
    d = d[d["urgency"].isin(["emergency", "urgent", "non-urgent"])]
    return dict(zip(d["question_code"], d["urgency"]))


# ---------------------------------------------------------------- key review
def flagged_items(parsed: pd.DataFrame, items: dict[str, Item]) -> list[str]:
    """Items whose pooled modal answer is a distractor for at least one model.

    Same rule as `items_flagged_for_key_review.csv` (scripts/supplementary.py).
    """
    codes = set()
    for (_, code), g in parsed[parsed["answer"].notna()].groupby(["model_id", "question_code"]):
        modal = int(g["pred_orig"].astype(int).value_counts().index[0])
        if modal != items[code].correct_orig:
            codes.add(code)
    return sorted(codes)


def export_key_review(parsed: pd.DataFrame, items: dict[str, Item], eval_codes: list[str],
                      out_blind: Path, out_verdict: Path, mapping_csv: Path, raters: list[str],
                      n_controls: int | None = None, language: str = "it", seed: int = 17,
                      force: bool = False) -> dict:
    """Blind two-phase review of the official key on flagged items mixed with control items.

    Phase 1 sheets (out_blind) show the case and the five options in a new random order,
    with an anonymous item id and no key. Phase 2 sheets (out_verdict) show the same items
    in the same order with the official key, and ask for a verdict. Raters must return
    phase 1 before they receive phase 2. The mapping (item id -> question code, group,
    display order) is written to mapping_csv, which must not be given to raters.
    """
    _check_no_overwrite([Path(out_blind) / f"revisione_cieca_{r}.xlsx" for r in raters]
                        + [Path(out_verdict) / f"revisione_in_chiaro_{r}.xlsx" for r in raters]
                        + [Path(mapping_csv)], force)
    flagged = [c for c in flagged_items(parsed, items) if c in set(eval_codes)]
    n_controls = len(flagged) if n_controls is None else n_controls
    pool = sorted(c for c in eval_codes if c not in set(flagged))
    controls = sorted(random.Random(f"{seed}:controls").sample(pool, min(n_controls, len(pool))))
    codes = flagged + controls
    order = list(codes)
    random.Random(f"{seed}:ids").shuffle(order)
    item_id = {c: f"D{i:02d}" for i, c in enumerate(order, 1)}

    # The official key is shown at each letter equally often (balanced, randomly assigned), so
    # that no position pattern can hint at it; the other options fill the remaining letters at random.
    ordered = sorted(codes, key=lambda x: item_id[x])
    key_pos = [k % 5 for k in range(len(ordered))]
    random.Random(f"{seed}:keypos").shuffle(key_pos)
    blind_rows, verdict_rows, mapping = [], [], []
    for c, kp in zip(ordered, key_pos):
        it = items[c]
        others = [k for k in range(5) if k != it.correct_orig]
        random.Random(f"{seed}:display:{c}").shuffle(others)
        perm = others[:kp] + [it.correct_orig] + others[kp:]  # perm[k] = original index shown as letter k
        opts = {f"option_{LETTERS[k]}": it.options[language][perm[k]] for k in range(5)}
        official = LETTERS[perm.index(it.correct_orig)]
        blind_rows.append({"row_id": None, "item_id": item_id[c], "case": it.question[language], **opts,
                           "blind_answer": None, "certainty": None, "multiple_defensible": None,
                           "notes": None})
        verdict_rows.append({"row_id": None, "item_id": item_id[c], "case": it.question[language], **opts,
                             "official_answer": official,
                             "official_answer_text": it.options[language][it.correct_orig],
                             "verdict": None, "alternative_answer": None, "source_ref": None,
                             "notes": None})
        mapping.append({"item_id": item_id[c], "question_code": c,
                        "group": "flagged" if c in flagged else "control",
                        "display_order": json.dumps(perm), "official_display_letter": official})

    widths = {"case": 70, "notes": 30, "item_id": 10, "official_answer_text": 30, "source_ref": 30,
              **{f"option_{x}": 26 for x in LETTERS}}
    files_blind, files_verdict = [], []
    for rater in raters:
        b = _shuffled(blind_rows, seed, rater)
        p = Path(out_blind) / f"revisione_cieca_{rater}.xlsx"
        _write_sheet(p, b, KEY_BLIND_RUBRIC[language], widths,
                     ["blind_answer", "certainty", "multiple_defensible", "notes"], language)
        files_blind.append(str(p))
        # phase 2: same order as the rater's phase 1
        pos = {r["item_id"]: r["row_id"] for r in b}
        v = sorted((dict(r) for r in verdict_rows), key=lambda r: pos[r["item_id"]])
        for r in v:
            r["row_id"] = pos[r["item_id"]]
        p = Path(out_verdict) / f"revisione_in_chiaro_{rater}.xlsx"
        _write_sheet(p, v, KEY_VERDICT_RUBRIC[language], widths,
                     ["verdict", "alternative_answer", "source_ref", "notes"], language)
        files_verdict.append(str(p))
    Path(mapping_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mapping).to_csv(mapping_csv, index=False)
    return {"n_flagged": len(flagged), "n_controls": len(controls), "flagged": flagged,
            "files_phase1": files_blind, "files_phase2": files_verdict, "mapping": str(mapping_csv)}


def import_key_review(blind_files: list[Path], verdict_files: list[Path], mapping_csv: Path,
                      out_csv: Path, adjudication: Path | None = None,
                      resolution: str = "adjudicated") -> dict:
    """Consolidate both phases of the key review and apply the pre-specified rule.

    An item's official key is *contested* when the final phase-2 verdict is 'debatable' or
    'wrong'. Blind (phase 1) agreement with the key is reported separately for flagged and
    control items.
    """
    mp = pd.read_csv(mapping_csv)
    perm = {r.item_id: json.loads(r.display_order) for r in mp.itertuples()}
    blind = {_rater_of(Path(f)): _read_sheet(Path(f)) for f in blind_files}
    verdict = {_rater_of(Path(f)): _read_sheet(Path(f)) for f in verdict_files}
    if set(blind) != set(verdict):
        raise ValueError(f"Phase 1 raters {sorted(blind)} differ from phase 2 raters {sorted(verdict)}")
    for n, s in blind.items():
        _complete({n: s}, ["item_id"], "blind_answer", False)
        _complete({n: s}, ["item_id"], "certainty", False)
    for n, s in verdict.items():
        need = s[s["verdict"].isin(["debatable", "wrong"]) & s["alternative_answer"].isna()]
        if len(need):
            raise ValueError(f"Rater {n}: rows {need['row_id'].tolist()} are judged debatable/wrong "
                             "but give no alternative answer")
    adj = _read_sheet(adjudication, {"final_decision": "verdict"}) if adjudication else None
    merged, report = _consolidate(
        verdict, ["item_id"], "verdict", adj, False, Path(out_csv).parent, _prefix_of(out_csv),
        KEY_VERDICT_RUBRIC["it"], "verdict", resolution=resolution,
        context_cols=["case"] + [f"option_{x}" for x in LETTERS] + ["official_answer", "official_answer_text"])
    out = mp[["item_id", "question_code", "group"]].merge(
        merged.rename(columns={"final": "final_verdict", "source": "verdict_source"}), on="item_id")
    names = list(blind)
    for n in names:
        b = blind[n].set_index("item_id")
        v = verdict[n].set_index("item_id")
        out[f"blind_orig_{n}"] = [perm[i][LETTERS.index(b.loc[i, "blind_answer"])] for i in out["item_id"]]
        out[f"blind_agrees_key_{n}"] = out[f"blind_orig_{n}"] == 0
        out[f"certainty_{n}"] = [int(b.loc[i, "certainty"]) for i in out["item_id"]]
        out[f"multiple_defensible_{n}"] = [b.loc[i, "multiple_defensible"] for i in out["item_id"]]
        out[f"alternative_orig_{n}"] = [perm[i][LETTERS.index(v.loc[i, "alternative_answer"])]
                                        if pd.notna(v.loc[i, "alternative_answer"]) else None
                                        for i in out["item_id"]]
        out[f"source_ref_{n}"] = [v.loc[i, "source_ref"] for i in out["item_id"]]
        out = out.rename(columns={n: f"verdict_{n}"})
    out["contested"] = [None if pd.isna(v) else v in ("debatable", "wrong") for v in out["final_verdict"]]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)

    if len(names) >= 2:
        a = pd.Series([x for x in out[f"blind_orig_{names[0]}"]]).astype(str)
        b = pd.Series([x for x in out[f"blind_orig_{names[1]}"]]).astype(str)
        report["blind_answer_agreement"] = interrater(a, b, ordinal=False)
    summary = {}
    for grp, g in out.groupby("group"):
        summary[grp] = {
            "n": int(len(g)),
            **{f"blind_agrees_key_{n}": float(g[f"blind_agrees_key_{n}"].mean()) for n in names},
            "final_verdicts": {k: int(v) for k, v in g["final_verdict"].value_counts(dropna=False).items()},
            "contested": sorted(g.loc[g["contested"] == True, "question_code"].tolist()),  # noqa: E712
        }
    report["by_group"] = summary
    contested = sorted(out.loc[out["contested"] == True, "question_code"].tolist())  # noqa: E712
    report["contested_items"] = contested
    if contested:
        report["sensitivity_command"] = ("prompteval analyze -c configs/main.yaml --exclude-items "
                                         + " ".join(contested) + " --label 'excluding contested keys'")
    report["final_file"] = str(out_csv)
    return report


# ---------------------------------------------------------------- references
def _norm_ref(r: str) -> str:
    r = r.lower()
    r = re.sub(r"[^\w\s]", " ", r)
    return re.sub(r"\s+", " ", r).strip()


def export_references(parsed: pd.DataFrame, out_path: Path, per_model: int = 150,
                      seed: int = 3, mapping_csv: Path | None = None, language: str = "it",
                      force: bool = False) -> dict:
    """Sample of unique C3 references per model, written blind to the model.

    out_path: .xlsx sheet for the verifier (references of all models mixed, no model id).
    mapping_csv: ref_id -> model and times cited (not for the verifier); declared
    'no verifiable source' counts go next to it.
    """
    out_path = Path(out_path)
    mapping_csv = Path(mapping_csv) if mapping_csv else out_path.with_name(out_path.stem + "_mapping.csv")
    _check_no_overwrite([out_path, mapping_csv], force)
    c3 = parsed[parsed["condition"].str.split("+").str[0] == "C3"]
    rows = []
    for _, r in c3.iterrows():
        refs = [x for x in str(r.get("references") or "").split(" || ") if x.strip() and x != "nan"]
        for ref in refs:
            rows.append({"model_id": r["model_id"], "reference": ref.strip(), "norm": _norm_ref(ref)})
    if not rows:
        return {"n_unique": 0}
    df = pd.DataFrame(rows)
    df["declared_none"] = df["norm"].str.contains("no verifiable source|nessuna fonte verificabile")
    stats = df.groupby("model_id").agg(n_refs=("reference", "size"),
                                       declared_none=("declared_none", "sum")).reset_index()
    cited = df[~df["declared_none"]]
    uniq = (cited.groupby(["model_id", "norm"])
            .agg(reference=("reference", "first"), times_cited=("reference", "size"))
            .reset_index())
    parts = [g.sample(n=min(per_model, len(g)), random_state=seed)
             for _, g in uniq.groupby("model_id")]
    sample = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    sample["ref_id"] = [f"F{i:03d}" for i in range(1, len(sample) + 1)]
    rows = [{"row_id": i, "ref_id": r.ref_id, "reference": r.reference, "ref_verdict": None, "notes": None}
            for i, r in enumerate(sample.itertuples(), 1)]
    _write_sheet(out_path, rows, REFERENCE_RUBRIC[language], {"reference": 90, "notes": 40, "ref_verdict": 22},
                 ["ref_verdict", "notes"], language)
    mapping_csv.parent.mkdir(parents=True, exist_ok=True)
    sample[["ref_id", "model_id", "times_cited", "reference"]].to_csv(mapping_csv, index=False)
    stats.to_csv(mapping_csv.with_name("references_counts.csv"), index=False)
    return {"n_unique": int(len(uniq)), "n_sampled": int(len(sample)),
            "by_model": {m: int(n) for m, n in sample["model_id"].value_counts().items()},
            "file": str(out_path), "mapping": str(mapping_csv)}


def import_references(sheet: Path, mapping_csv: Path, out_csv: Path) -> dict:
    s = _read_sheet(Path(sheet))
    _complete({"verifier": s}, ["ref_id"], "ref_verdict", False)
    mp = pd.read_csv(mapping_csv)
    d = mp.merge(s[["ref_id", "ref_verdict", "notes"]], on="ref_id", how="left")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_csv, index=False)
    tab = d.groupby(["model_id", "ref_verdict"]).size().unstack(fill_value=0)
    return {"by_model": {m: {k: int(v) for k, v in r.items()} for m, r in tab.iterrows()},
            "final_file": str(out_csv)}
