# Mixed-effects logistic regression on response-level correctness.
# Input: results/<experiment>/analysis/responses_long.csv (written by `prompteval analyze`).
#
#   Rscript analysis_r/glmm.R results/main/analysis/responses_long.csv C0          # as pre-specified
#   Rscript analysis_r/glmm.R results/main/analysis/responses_long.csv C0 cell     # + cell intercept
#
# Model: correct ~ condition * model * language + (1 | question_code)
# Runs of the same question share the random intercept. Reported:
#   - Type II Wald chi-square tests for each term (car::Anova)
#   - odds ratios of each condition vs the reference within model x language (emmeans),
#     Holm-adjusted within each model x language.
# Packages: lme4, emmeans, car  (install.packages(c("lme4", "emmeans", "car")))
#
# Third argument "cell" (post-hoc, METHODOLOGY.md §15 A3): adds a random intercept for each
# question x model x language x condition cell, i.e. for the 10 repeated runs of the same prompt.
# Without it, those runs are treated as independent given the question, which understates the
# standard errors when run-to-run agreement is high. Outputs get the suffix _cell.
# Not executed in this repository's automated tests (no R in CI); the Python
# GEE in prompteval.stats is the population-averaged counterpart.

suppressPackageStartupMessages({
  library(lme4)
  library(emmeans)
  library(car)
})

args <- commandArgs(trailingOnly = TRUE)
path <- if (length(args) >= 1) args[1] else "results/main/analysis/responses_long.csv"
ref  <- if (length(args) >= 2) args[2] else "C0"
cell <- length(args) >= 3 && args[3] == "cell"

d <- read.csv(path, stringsAsFactors = FALSE)
d$condition <- relevel(factor(d$condition), ref = ref)
d$model_id <- factor(d$model_id)
d$language <- factor(d$language)
d$question_code <- factor(d$question_code)

terms <- "condition"
if (nlevels(d$model_id) > 1) terms <- paste(terms, "* model_id")
if (nlevels(d$language) > 1) terms <- paste(terms, "* language")
re <- "+ (1 | question_code)"
if (cell) {
  d$cell <- factor(paste(d$question_code, d$model_id, d$language, d$condition, sep = "|"))
  re <- paste(re, "+ (1 | cell)")
}
f <- as.formula(paste("correct ~", terms, re))

fit <- glmer(f, data = d, family = binomial,
             control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
cat("Formula:", deparse(f), "\n\n")
print(summary(fit))
cat("\nType II Wald chi-square tests\n")
print(Anova(fit, type = 2))

by <- c()
if (nlevels(d$model_id) > 1) by <- c(by, "model_id")
if (nlevels(d$language) > 1) by <- c(by, "language")
spec <- if (length(by)) as.formula(paste("~ condition |", paste(by, collapse = " * "))) else ~ condition
em <- emmeans(fit, spec)
ct <- contrast(em, method = "trt.vs.ctrl", ref = 1, adjust = "holm")
out <- summary(ct, type = "response", infer = c(TRUE, TRUE))
cat("\nOdds ratios vs", ref, "(Holm within model x language)\n")
print(out)
suffix <- if (cell) "glmm_condition_effects_cell.csv" else "glmm_condition_effects.csv"
write.csv(as.data.frame(out), sub("responses_long.csv$", suffix, path), row.names = FALSE)
