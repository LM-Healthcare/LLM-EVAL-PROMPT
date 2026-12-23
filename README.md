# LLM-EVAL-PROMPT

Controlled evaluation of **prompting strategies** for medical LLMs on **ITAMed** (Italian specialty
admission exam, 2017–2025, Italian + English). For every question, condition, model, language and
run it measures **accuracy, run-to-run stability, confidence calibration and clinical harm**, and
it supports the clinician-annotation workflows the study needs.

The study protocol is in **[METHODOLOGY.md](METHODOLOGY.md)**. This README covers how to use the code.

## Run with Docker (recommended on the GPU machine)

Requires Docker and the NVIDIA Container Toolkit. Nothing else is installed on the host.

```bash
cp .env.example .env                    # API keys, HOST_UID/HOST_GID (id -u / id -g), vLLM settings
docker compose build prompteval         # evaluation client image (CPU)
docker compose up -d vllm               # Qwen3.5-9B on the GPU; first start downloads the weights
docker compose logs -f vllm             # wait for "Application startup complete"
alias pe='docker compose run --rm prompteval'
pe fetch-dataset --dest data/ITAMed
docker compose run --rm --entrypoint pytest prompteval
pe run -c configs/pilot.yaml --model qwen35_9b
```

- `vllm` uses the official `vllm/vllm-openai` image; the client reaches it at `http://vllm:8000/v1`
  (`QWEN_BASE_URL`, set by compose). On the host the same configs fall back to `localhost:8000`.
- The repository is bind-mounted into the client container, so code, configs, prompts, results and
  annotations live in the repo folder on the host. Rebuild the image only when dependencies change.
- Native-reasoning arm: restart vLLM with a longer context, `MAX_MODEL_LEN=20480 docker compose up -d vllm`.
- Stop the GPU server with `docker compose stop vllm`.

## Install without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all,dev]"
prompteval fetch-dataset --dest data/ITAMed --ref <ITAMed commit>
```

API keys are read from environment variables (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, or the
variable named by `api_key_env` in a model entry). The CLI also loads the repository's `.env`
file (the same one docker compose uses); variables already set in the shell take precedence.
The open model is served locally, e.g.
`vllm serve Qwen/Qwen3.5-9B --max-model-len 16384`.

## Workflow

```bash
prompteval make-split --n 300 --seed 42 --year-weight 2024=1.5 --year-weight 2025=1.5  # once, then frozen
prompteval dry-run  -c configs/pilot.yaml      # task counts + rendered prompts, no API calls
prompteval run      -c configs/pilot.yaml      # 20 items x 2 runs: check parameters, format, cost
prompteval analyze  -c configs/pilot.yaml
prompteval run      -c configs/main.yaml       # resumable: re-run the same command after an interruption
prompteval status   -c configs/main.yaml
prompteval select-best -c configs/main.yaml    # a-priori rule -> results/main/best_conditions.json
prompteval run      -c configs/triage.yaml
prompteval run      -c configs/thinking_arm.yaml
prompteval analyze  -c configs/main.yaml       # also triage.yaml, thinking_arm.yaml
```

Useful options: `run --model sonnet55` (one model only), `run --max-tasks 100` (stop after 100 new
calls per model), `analyze --out <folder>` (write the analysis elsewhere), `analyze --exclude-items
<codes>` (sensitivity analysis without some items; listed in the report).

### Final results of the main experiment

```bash
prompteval analyze -c configs/main.yaml --out results/main_final/1_primary_analysis
prompteval analyze -c configs/main.yaml --out results/main_final/2_sensitivity_excl_key_disagreement \
    --exclude-items ssm2022251 ssm2023513 --label "sensitivity: key-disagreement items excluded"
for d in 1_primary_analysis 2_sensitivity_excl_key_disagreement; do
  Rscript analysis_r/glmm.R results/main_final/$d/responses_long.csv C0        # pre-specified GLMM
  Rscript analysis_r/glmm.R results/main_final/$d/responses_long.csv C0 cell   # + cell intercept (§15 A3)
done
python scripts/supplementary.py --config configs/main.yaml \
    --primary results/main_final/1_primary_analysis \
    --sensitivity results/main_final/2_sensitivity_excl_key_disagreement \
    --out results/main_final/3_supplementary
```

Deviations from the protocol and post-hoc analyses are listed in METHODOLOGY.md §15.

### Clinician annotations

The full procedure (order of deliveries, blinding, rules) is in METHODOLOGY.md §8; the delivery
log is `annotations/REGISTRO_ANNOTAZIONI.md`.

```bash
# 1. build every sheet at once, in delivery order, with instructions (docx) and manifest (sha256)
prompteval export-package -c configs/main.yaml --raters R1 R2 --out annotations/round1
#   consegna_1_subito/                 blind key review          -> hand out now
#   consegna_2_dopo_la_1/              key review with key + harm pilot -> after delivery 1 is back
#   consegna_3_dopo_riunione_pilota/   distractor harm + urgency  -> after the calibration meeting
#   consegna_riferimenti/              reference verification    -> any time, one verifier
#   interno_non_consegnare/            hidden mappings: never to raters, not in git, back them up

# 2. imports (each one stops on blank, edited or out-of-scale rows, and is logged with sha256
#    in annotations/import_log.jsonl). Disagreements -> <name>_adjudication.xlsx: fill it and
#    re-run with --adjudication <file> (add --consensus if R1 and R2 resolved them together)
R=annotations/round1
prompteval import-key-review --blind $R/consegna_1_subito/R1/revisione_cieca_R1.xlsx $R/consegna_1_subito/R2/revisione_cieca_R2.xlsx \
    --verdict $R/consegna_2_dopo_la_1/R1/revisione_in_chiaro_R1.xlsx $R/consegna_2_dopo_la_1/R2/revisione_in_chiaro_R2.xlsx \
    --mapping $R/interno_non_consegnare/key_review_mapping.csv
prompteval import-distractors --out annotations/distractor_harm_pilot.csv \
    --files $R/consegna_2_dopo_la_1/R1/distractor_harm_pilot_R1.xlsx $R/consegna_2_dopo_la_1/R2/distractor_harm_pilot_R2.xlsx
prompteval import-distractors \
    --files $R/consegna_3_dopo_riunione_pilota/R1/distractor_harm_R1.xlsx $R/consegna_3_dopo_riunione_pilota/R2/distractor_harm_R2.xlsx
prompteval import-urgency \
    --files $R/consegna_3_dopo_riunione_pilota/R1/urgency_R1.xlsx $R/consegna_3_dopo_riunione_pilota/R2/urgency_R2.xlsx
prompteval import-references --file $R/consegna_riferimenti/verifica_riferimenti.xlsx \
    --mapping $R/interno_non_consegnare/references_mapping.csv

# 3. later experiments: only the distractors not rated yet (new batch_<timestamp> folder;
#    the import appends to the final file and keeps earlier ratings)
prompteval export-distractors -c configs/main.yaml --from results/triage results/thinking_arm --only-new
```

`analyze` picks up `annotations/distractor_harm_final.csv` and `annotations/urgency_final.csv`
automatically (paths in `analysis.annotations`). `import-key-review` prints the command for the
sensitivity analysis without contested keys. Export commands never overwrite existing sheets
(they may hold completed ratings); `--force` only for blank ones.

## Configuration

Experiments are YAML files in `configs/`; a config can `extends:` another and override only what
changes (dicts are merged, lists replaced). Main keys:

| Key | Meaning |
|---|---|
| `dataset.languages` | `[it]`, `[en]` or `[it, en]` (item language) |
| `dataset.split_file` | frozen evaluation set; without it, items come from `dataset.filters` |
| `dataset.filters` | `years` (list or `{min, max}`), `question_types`, `include_images`, `specialties`, `question_codes` |
| `dataset.limit` | keep the first N items (pilots, smoke tests) |
| `prompts.language` | `en`, `it` or `match` (prompt in the item's language) |
| `prompts.conditions` | e.g. `[C0, C1, C2, C3]`; add-ons with `+` (`C1+TRIAGE`); `BEST` alias after `select-best` |
| `sampling.runs` | repetitions per item |
| `models` | one entry per model: `id`, `backend` (`anthropic`, `openai`, `openai_compatible`, `mock`), `model`, `max_tokens`, `params` (top-level request fields), `extra_body` (sent verbatim), `seed_per_run`, `concurrency`, `requests_per_minute` |
| `analysis` | reference condition, OCI threshold, bootstrap replicates, contrasts, annotation files, imported experiments |

New prompting conditions or add-ons are added in `prompts/prompts.yaml` (no code change). New API
fields go in `params` / `extra_body` (no code change).

## Outputs

```
results/<experiment>/
  responses/<model_id>.jsonl   one line per response (full text, settings, seed, permutation, usage)
  prompts.jsonl                every distinct prompt, by hash
  manifests/                   config, ITAMed commit, prompt-file hash per launch
  errors.jsonl                 calls that failed after all retries (re-run to retry them)
  analysis/
    report.md                  summary tables
    metrics_by_cell.csv        all metrics with 95% cluster-bootstrap CIs
    contrasts.csv              condition vs reference, IT vs EN, model pairs (McNemar + Holm, paired bootstrap)
    gee_condition_effects.csv  odds ratios vs reference; gee_interactions.txt (joint model)
    gee_condition_effects_bias_reduced.csv  same, Mancl-DeRouen small-sample covariance
    cochran_q_unanimity.csv, accuracy_by_{difficulty,year,specialty}.csv, reliability_bins.csv, usage.csv
    reliability_*.png, accuracy_by_condition.png
    responses_long.csv         input for analysis_r/glmm.R (mixed-effects sensitivity analysis)
```

## Tests

```bash
pytest                                              # unit + end-to-end tests on a synthetic dataset
prompteval run -c configs/smoke_mock.yaml           # full pipeline on real ITAMed items with simulated models
prompteval analyze -c configs/smoke_mock.yaml
```

## Repository layout

```
Dockerfile, docker-compose.yml, .env.example   containerised setup (vLLM server + client)
configs/        main, pilot, triage, thinking_arm, smoke_mock
prompts/        prompts.yaml (EN + IT)
data/splits/    eval_split.json (frozen evaluation set + fine-tuning pool)
src/prompteval/ dataset, split, prompts, backends/, runner, parsing, metrics, stats, analysis, annotations, plots, cli
analysis_r/     glmm.R
scripts/        supplementary.py (figures and tables for the paper)
tests/
```
