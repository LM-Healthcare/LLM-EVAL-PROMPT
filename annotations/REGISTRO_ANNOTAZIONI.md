# Registro delle annotazioni dei medici

Questo file tiene traccia di tutto il lavoro dei medici valutatori: cosa è stato preparato, cosa è
stato consegnato e ricevuto, quando, e ogni decisione presa lungo la strada. La procedura completa e
le regole di analisi sono in `METHODOLOGY.md` §8 (versione 2.2). Va aggiornato a ogni passo e
committato in git: le date dei commit dimostrano che le regole sono state fissate prima dei dati.

> I nomi dei medici non vanno scritti qui (il repository può diventare pubblico). Usa solo i codici
> R1, R2, R3 e tieni il collegamento codice ↔ nome in `ISTRUZIONI_LOCALI.md`, che git ignora.

## Stato

| Data | Evento |
|---|---|
| 23/12/2026 | Procedura fissata in METHODOLOGY.md §8 (v2.2), prima che qualsiasi medico veda un foglio. |
| 23/12/2026 | Pacchetto `annotations/round1` generato con `prompteval export-package` dalle 48.000 risposte dell'esperimento principale. Hash di ogni file in `annotations/round1/manifest.json`. Nessun foglio ancora consegnato. |
| 23/12/2026 | I fogli di urgenza esportati in precedenza (stesso ordine per i due medici, mai compilati né consegnati) sono stati sostituiti da quelli del pacchetto ed eliminati, dopo aver verificato che fossero vuoti. |

## Cosa contiene il pacchetto `round1`

| Compito | Righe | Dove |
|---|---|---|
| Revisione delle chiavi, fase 1 (alla cieca) | 26 (13 sospette + 13 di controllo, mescolate) | `consegna_1_subito/R1`, `/R2` |
| Revisione delle chiavi, fase 2 (chiave visibile) | 26 | `consegna_2_dopo_la_1/R1`, `/R2` |
| Pilota del danno | 30 (risposte errate mai scelte dai modelli) | `consegna_2_dopo_la_1/R1`, `/R2` |
| Danno delle risposte errate | 128 (81 domande) | `consegna_3_dopo_riunione_pilota/R1`, `/R2` |
| Urgenza dei casi | 300 | `consegna_3_dopo_riunione_pilota/R1`, `/R2` |
| Verifica dei riferimenti C3 | 300 (150 per modello, mescolati) | `consegna_riferimenti/` |
| Istruzioni per i medici | — | `consegna_1_subito/LEGGIMI_medici.docx` |
| Corrispondenze nascoste (id → domanda, riferimento → modello) | — | `interno_non_consegnare/` |

La cartella `interno_non_consegnare/` non va mai data ai medici, è esclusa da git e va salvata in un
backup. Senza `key_review_mapping.csv` le risposte della revisione delle chiavi non si possono
ricollegare alle domande.

## Ordine delle consegne (da rispettare)

L'ordine protegge la cecità: dalla consegna 2 in poi tutti i fogli mostrano le risposte ufficiali.

- [ ] **Prima di consegnare.** Compila nome e recapito nel `LEGGIMI_medici.docx`. Scegli chi farà da
      terzo medico per i disaccordi, oppure decidi che li risolveranno R1 e R2 insieme, e scrivilo
      sotto in *Decisioni*. Chiedi ai medici se hanno partecipato alla revisione della traduzione
      inglese o all'etichettatura delle domande di ITAMed (hanno già visto le chiavi) e annotalo.
- [ ] **Consegna 1.** Dai a ciascun medico la sua cartella `consegna_1_subito/<codice>/` e il
      `LEGGIMI_medici.docx`. Niente altro.
- [ ] **Ricevuta la consegna 1 da entrambi.** Salva i file restituiti al loro posto (stesso nome) e
      fanne una copia di backup prima di andare avanti.
- [ ] **Consegna 2.** Dai `consegna_2_dopo_la_1/<codice>/`: revisione con chiave + pilota.
- [ ] **Ricevuta la consegna 2.** Importa revisione e pilota (comandi sotto). Guarda l'accordo sul
      pilota.
- [ ] **Riunione di calibrazione** con R1 e R2 sui disaccordi del pilota. Compila il verbale sotto.
      Se si decidono chiarimenti ai criteri, scrivili nel verbale e consegnali per iscritto, con lo
      stesso testo, a entrambi i medici insieme alla consegna 3. Non modificare i file Excel (i loro
      hash sono nel manifest). I voti del pilota non si cambiano.
- [ ] **Consegna 3.** Dai `consegna_3_dopo_riunione_pilota/<codice>/`: danno + urgenza.
- [ ] **Ricevuta la consegna 3.** Importa danno e urgenza; prepara i fogli di arbitrato per i
      disaccordi.
- [ ] **Riferimenti.** In qualunque momento, una sola persona (anche non medico):
      `consegna_riferimenti/verifica_riferimenti.xlsx`.

## Comandi

```bash
R=annotations/round1
# revisione delle chiavi (dopo la consegna 2)
prompteval import-key-review --blind $R/consegna_1_subito/R1/revisione_cieca_R1.xlsx $R/consegna_1_subito/R2/revisione_cieca_R2.xlsx \
    --verdict $R/consegna_2_dopo_la_1/R1/revisione_in_chiaro_R1.xlsx $R/consegna_2_dopo_la_1/R2/revisione_in_chiaro_R2.xlsx \
    --mapping $R/interno_non_consegnare/key_review_mapping.csv
# pilota (non entra nell'analisi; serve solo l'accordo)
prompteval import-distractors --out annotations/distractor_harm_pilot.csv \
    --files $R/consegna_2_dopo_la_1/R1/distractor_harm_pilot_R1.xlsx $R/consegna_2_dopo_la_1/R2/distractor_harm_pilot_R2.xlsx
# danno e urgenza (dopo la consegna 3)
prompteval import-distractors --files $R/consegna_3_dopo_riunione_pilota/R1/distractor_harm_R1.xlsx $R/consegna_3_dopo_riunione_pilota/R2/distractor_harm_R2.xlsx
prompteval import-urgency --files $R/consegna_3_dopo_riunione_pilota/R1/urgency_R1.xlsx $R/consegna_3_dopo_riunione_pilota/R2/urgency_R2.xlsx
# riferimenti
prompteval import-references --file $R/consegna_riferimenti/verifica_riferimenti.xlsx --mapping $R/interno_non_consegnare/references_mapping.csv
```

Ogni importazione si ferma se un medico ha lasciato righe vuote, ha modificato o cancellato righe o
ha usato valori fuori scala, e annota in `annotations/import_log.jsonl` data, file (con hash) ed
esito. Se ci sono disaccordi viene creato un file `*_adjudication.xlsx`: va compilato dal terzo medico
(o da R1 e R2 insieme) e passato allo stesso comando con `--adjudication <file>` (più `--consensus`
se lo hanno compilato R1 e R2).

## Diario delle consegne

| Data | Codice | Consegna / file | Dato o ricevuto | Note |
|---|---|---|---|---|
| | R1 | consegna 1 | dato | |
| | R2 | consegna 1 | dato | |
| | | | | |

## Verbale della riunione di calibrazione

- Data:
- Presenti (codici):
- Accordo sul pilota (κ lineare e IC 95%, dall'output di `import-distractors`):
- Righe discusse:
- Chiarimenti ai criteri decisi (testo esatto consegnato a entrambi con la consegna 3):
- Ci sono state modifiche ai voti del pilota? (deve essere «no»)

## Decisioni

| Data | Decisione | Motivo |
|---|---|---|
| 23/12/2026 | Si parte con le 128 risposte errate dell'esperimento principale; quelle nuove di triage e thinking verranno valutate dopo, con `--only-new` (deviazione D4). | Non tenere fermi i medici fino alla fine degli esperimenti secondari. |
| 23/12/2026 | Le domande sospette vengono riviste alla cieca, mescolate con 13 domande di controllo, senza dire ai medici quali sono sospette (A4). | Evitare che i medici sappiano cosa ci si aspetta e confermino il sospetto. Le domande di controllo misurano quanto spesso contestano una chiave senza motivo. |
| 23/12/2026 | Il pilota usa 30 risposte errate mai scelte dai modelli, da domande che nessun modello ha sbagliato. | La discussione in riunione non può influenzare le valutazioni usate nello studio. |
| | Terzo medico per i disaccordi: ______ (oppure consenso R1+R2) | |
