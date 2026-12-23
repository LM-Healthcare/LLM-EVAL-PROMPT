"""Build the physician annotation package: sheets in delivery order, instructions, manifest.

Layout (out = e.g. annotations/round1):

    consegna_1_subito/                     LEGGIMI_medici.docx, R1/, R2/  (blind key review)
    consegna_2_dopo_la_1/                  R1/, R2/  (key review with official key, harm pilot)
    consegna_3_dopo_riunione_pilota/       R1/, R2/  (distractor harm, urgency)
    consegna_riferimenti/                  reference verification (one verifier, any time)
    interno_non_consegnare/                key-review and reference mappings (never to raters)
    manifest.json                          what was exported, from which data, with sha256

The order matters for blinding: every sheet after delivery 1 shows official keys, so the
blind key review must be returned before anything else is handed out.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from . import __version__
from .annotations import (export_distractor_pilot, export_distractor_sheets, export_key_review,
                          export_references, export_urgency_sheets)
from .dataset import Item

DELIVERIES = {
    1: "consegna_1_subito",
    2: "consegna_2_dopo_la_1",
    3: "consegna_3_dopo_riunione_pilota",
    "ref": "consegna_riferimenti",
    "int": "interno_non_consegnare",
}
SEEDS = {"key_review": 17, "pilot": 13, "harm": 7, "urgency": 11, "references": 3}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None}


def _by_rater(src: Path, dest_root: Path, raters: list[str]) -> None:
    """Move <name>_<rater>.xlsx files into dest_root/<rater>/."""
    for f in sorted(Path(src).glob("*.xlsx")):
        rater = f.stem.split("_")[-1]
        if rater in raters:
            (dest_root / rater).mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), dest_root / rater / f.name)
    if src != dest_root and Path(src).exists() and not any(Path(src).iterdir()):
        Path(src).rmdir()


def build_package(parsed: pd.DataFrame, items: dict[str, Item], eval_items: list[Item], out: Path,
                  raters: list[str], responses_dirs: list[str], language: str = "it",
                  pilot_n: int = 30, references_per_model: int = 150, force: bool = False) -> dict:
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} already exists and is not empty: it may hold sheets already handed "
                              "out. Choose a new --out (e.g. round2) or pass --force if it is blank.")
    if force and out.exists():
        shutil.rmtree(out)
    d = {k: out / v for k, v in DELIVERIES.items()}
    eval_codes = [it.code for it in eval_items]
    tmp = out / "_tmp"

    kr = export_key_review(parsed, items, eval_codes, tmp / "1", tmp / "2",
                           d["int"] / "key_review_mapping.csv", raters, language=language,
                           seed=SEEDS["key_review"])
    _by_rater(tmp / "1", d[1], raters)
    _by_rater(tmp / "2", d[2], raters)

    pilot = export_distractor_pilot(parsed, items, eval_codes, tmp / "p", raters, n=pilot_n,
                                    language=language, seed=SEEDS["pilot"])
    _by_rater(tmp / "p", d[2], raters)

    harm = export_distractor_sheets(parsed, items, tmp / "h", raters, language, seed=SEEDS["harm"])
    _by_rater(tmp / "h", d[3], raters)

    urg = export_urgency_sheets(eval_items, tmp / "u", raters, language, seed=SEEDS["urgency"])
    _by_rater(tmp / "u", d[3], raters)

    ref = export_references(parsed, d["ref"] / "verifica_riferimenti.xlsx", references_per_model,
                            seed=SEEDS["references"], mapping_csv=d["int"] / "references_mapping.csv",
                            language=language)
    if tmp.exists():
        shutil.rmtree(tmp)

    from .rater_docs import write_instructions
    write_instructions(d[1] / "LEGGIMI_medici.docx", raters=raters, n_key=kr["n_flagged"] + kr["n_controls"],
                       n_pilot=pilot["n_distractors"], n_harm=harm["n_distractors"], n_urgency=urg["n_cases"])

    files = {str(p.relative_to(out)).replace("\\", "/"): sha256(p)
             for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    manifest = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "prompteval_version": __version__,
        "git": _git(),
        "source": {"responses_dirs": responses_dirs, "n_responses": int(len(parsed)),
                   "n_with_answer": int(parsed["answer"].notna().sum()), "n_eval_items": len(eval_codes)},
        "language": language,
        "raters": raters,
        "seeds": SEEDS,
        "delivery_order": [
            "1: blind key review (consegna_1_subito) – nothing else may be handed out before it is returned",
            "2: key review with official key + harm pilot (consegna_2_dopo_la_1)",
            "calibration meeting on the pilot; pilot ratings frozen and not used in the analysis",
            "3: distractor harm + urgency (consegna_3_dopo_riunione_pilota)",
            "references: any time, one verifier (consegna_riferimenti)",
        ],
        "tasks": {
            "key_review": {"n_flagged": kr["n_flagged"], "n_controls": kr["n_controls"],
                           "flagged": kr["flagged"],
                           "rule": "pooled modal answer is a distractor for at least one model; "
                                   "controls: random sample of the other evaluation items"},
            "harm_pilot": {"n": pilot["n_distractors"], "keys": pilot["keys"],
                           "rule": "one never-chosen distractor from each of n items that no model got wrong"},
            "harm": {"n": harm["n_distractors"], "n_items": harm["n_items"], "keys": harm["keys"],
                     "rule": "every distractor chosen at least once in the source experiments"},
            "urgency": {"n": urg["n_cases"]},
            "references": {k: v for k, v in ref.items() if k not in ("file", "mapping")},
        },
        "files_sha256": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"out": str(out), "key_review": f"{kr['n_flagged']} flagged + {kr['n_controls']} controls",
            "harm_pilot": pilot["n_distractors"], "harm": harm["n_distractors"],
            "urgency": urg["n_cases"], "references": ref.get("n_sampled", 0),
            "manifest": str(out / "manifest.json")}
