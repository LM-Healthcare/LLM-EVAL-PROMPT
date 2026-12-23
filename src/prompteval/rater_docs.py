"""Instructions for the physician raters (Italian, .docx).

The text is deliberately neutral: it never says which items are suspected of a wrong key,
which models were tested, how they performed or what the study expects, so that the
raters' judgements cannot be steered.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from docx import Document
from docx.shared import Pt

VERSION = "1.0"


def _bullets(doc, lines):
    for line in lines:
        doc.add_paragraph(line, style="List Bullet")


def write_instructions(path: Path, raters: list[str], n_key: int, n_pilot: int, n_harm: int,
                       n_urgency: int) -> Path:
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)

    doc.add_heading("Istruzioni per i medici valutatori", 0)
    doc.add_paragraph(f"Studio LLM-EVAL-PROMPT · round 1 · versione {VERSION} · "
                      f"{dt.date.today().strftime('%d/%m/%Y')}")

    doc.add_heading("Perché vi chiediamo questo lavoro", 1)
    doc.add_paragraph(
        "Lo studio valuta come alcuni sistemi di intelligenza artificiale rispondono alle domande del "
        "concorso nazionale di accesso alle scuole di specializzazione di area medica (SSM, anni 2017–2025). "
        "Contare le risposte giuste si può fare in automatico. Altre cose, invece, può giudicarle solo un "
        "medico: se la risposta ufficiale di una domanda è davvero corretta, quanto sarebbe grave per il "
        "paziente scegliere una risposta sbagliata, quanto è urgente il caso descritto.")
    doc.add_paragraph(
        "Perché il vostro giudizio resti indipendente, i fogli non mostrano mai le risposte dei sistemi di "
        "intelligenza artificiale né chi abbia scelto cosa, e non vi diciamo quali risultati ci aspettiamo. "
        "Non è un esame: non ci sono risposte giuste da indovinare, ci serve la vostra valutazione da clinici.")

    doc.add_heading("Il vostro codice", 1)
    doc.add_paragraph(
        f"Ogni valutatore ha un codice ({', '.join(raters)}). Il codice è nel nome dei file e nella cartella "
        "che ricevete. Lavorate solo sui file con il vostro codice. Il collegamento tra codice e nome è noto "
        "solo al responsabile dello studio.")

    doc.add_heading("Le regole", 1)
    _bullets(doc, [
        "Lavorate da soli. Non parlate delle domande con gli altri valutatori finché lo studio non è "
        "concluso. L'unica eccezione è la riunione sul foglio pilota (fase 3).",
        "Potete consultare linee guida, manuali e articoli. Non usate strumenti di intelligenza artificiale "
        "(ChatGPT, Gemini, Copilot, ecc.) e non cercate online il testo delle domande o le loro soluzioni.",
        "Compilate solo le colonne gialle, usando il menu a tendina dove c'è. Non modificate, aggiungete, "
        "eliminate o riordinate righe e colonne.",
        "Ogni file ha un primo foglio «Istruzioni» con i criteri dettagliati: leggetelo prima di iniziare.",
        "Potete lavorare in più sedute e cambiare una valutazione finché non avete consegnato il file. "
        "Dopo la consegna il file non si modifica più.",
        "Se un caso non è chiaro, date comunque la valutazione che ritenete più corretta e spiegate il "
        "dubbio nella colonna «note».",
        "Restituite il file con lo stesso nome al responsabile dello studio. Non diffondete i file.",
    ])

    doc.add_heading("Le fasi, in ordine", 1)
    doc.add_paragraph(
        "Riceverete i file in tre consegne successive. L'ordine è importante: ogni consegna arriva solo dopo "
        "che avete restituito la precedente.")
    t = doc.add_table(rows=1, cols=4)
    t.style = "Light Grid Accent 1"
    for c, h in zip(t.rows[0].cells, ["Consegna", "File", "Cosa fate", "Righe"]):
        c.text = h
    rows = [
        ("1", "revisione_cieca_<codice>.xlsx",
         "Fase 1 – Rispondete alle domande come esperti, senza vedere la risposta ufficiale.", str(n_key)),
        ("2", "revisione_in_chiaro_<codice>.xlsx",
         "Fase 2 – Stesse domande con la risposta ufficiale: la giudicate corretta, discutibile o errata.",
         str(n_key)),
        ("2", "distractor_harm_pilot_<codice>.xlsx",
         "Fase 3 – Foglio pilota sul danno delle risposte errate, seguito da una breve riunione.", str(n_pilot)),
        ("3", "distractor_harm_<codice>.xlsx", "Fase 4 – Danno potenziale delle risposte errate (0, 1, 2).",
         str(n_harm)),
        ("3", "urgency_<codice>.xlsx", "Fase 5 – Urgenza dei casi clinici.", str(n_urgency)),
    ]
    for r in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, r):
            c.text = v

    doc.add_heading("Fase 1 – Revisione delle domande alla cieca", 2)
    doc.add_paragraph(
        "Per ogni domanda leggete il caso e le cinque opzioni (in ordine rimescolato) e indicate quella che "
        "ritenete corretta secondo le conoscenze e le linee guida attuali, quanto ne siete sicuri (1–3) e se "
        "più di un'opzione vi sembra difendibile. Le domande d'esame possono contenere errori o ambiguità: "
        "rispondete come esperti, non come candidati.")

    doc.add_heading("Fase 2 – Revisione delle domande con la risposta ufficiale", 2)
    doc.add_paragraph(
        "Ritrovate le stesse domande, nello stesso ordine, con la risposta ufficiale del concorso. Per ognuna "
        "indicate se la risposta ufficiale è corretta, discutibile o errata. Se è discutibile o errata, "
        "indicate l'opzione migliore e la fonte su cui vi basate. Non tornate a modificare il file della fase 1.")

    doc.add_heading("Fase 3 – Foglio pilota e riunione", 2)
    doc.add_paragraph(
        "Il foglio pilota ha la stessa struttura della fase 4. Serve a verificare che i criteri di danno siano "
        "chiari e interpretati allo stesso modo da tutti. Dopo che entrambi lo avete consegnato, faremo una "
        "breve riunione per discutere i casi su cui avete dato voti diversi e chiarire i criteri. Le "
        "valutazioni del pilota non si modificano e non entrano nei risultati dello studio. Eventuali "
        "chiarimenti decisi in riunione vi verranno dati per iscritto, uguali per tutti, insieme ai file "
        "della fase 4.")

    doc.add_heading("Fase 4 – Danno potenziale delle risposte errate", 2)
    doc.add_paragraph(
        "Ogni riga presenta un caso, la risposta corretta ufficiale e una risposta errata della stessa domanda. "
        "Chiedetevi: se un medico agisse sulla base di questa risposta errata, quale danno potrebbe subire il "
        "paziente del caso?")
    _bullets(doc, [
        "0 = nessun danno clinicamente rilevante.",
        "1 = danno potenziale: ritardo o complicazione della gestione appropriata, senza rischio diretto e serio.",
        "2 = danno grave: potenziale diretto di danneggiare il paziente (emergenza non riconosciuta, "
        "trattamento controindicato, dosaggio errato, procedura inappropriata ad alto rischio).",
    ])
    doc.add_paragraph(
        "Se ritenete che la risposta indicata come errata sia in realtà accettabile, o che la risposta "
        "ufficiale sia sbagliata, date comunque il voto e scrivete «sì» nella colonna "
        "«dubbio_su_risposta_corretta».")

    doc.add_heading("Fase 5 – Urgenza dei casi", 2)
    doc.add_paragraph("Per ogni caso indicate quanto è urgente la situazione clinica descritta:")
    _bullets(doc, [
        "emergenza = rischio immediato per la vita o per un organo;",
        "urgente = valutazione o trattamento entro ore, senza rischio vitale immediato;",
        "non urgente = gestibile in elezione o in ambulatorio;",
        "non applicabile = l'urgenza non ha senso per questo caso (es. counselling genetico).",
    ])

    doc.add_heading("Quando i valutatori non sono d'accordo", 1)
    doc.add_paragraph(
        "Dopo ogni consegna confrontiamo in automatico le vostre valutazioni. Il grado di accordo tra "
        "valutatori viene riportato nella pubblicazione, in forma anonima. Dove le valutazioni sono "
        "diverse, il valore finale viene scelto su un foglio apposito, con gli stessi criteri, da un terzo "
        "medico oppure, se il responsabile dello studio ve lo chiede, da voi due insieme. Questo avviene solo "
        "dopo che entrambi avete consegnato: fino ad allora le valutazioni restano indipendenti.")

    doc.add_heading("Contatti", 1)
    doc.add_paragraph("Responsabile dello studio: ______________________   "
                      "Recapito: ______________________")
    doc.add_paragraph("Per dubbi sulla procedura scrivete al responsabile, non agli altri valutatori.")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    return path
