# Write-up outline

An outline for the author's written account of the project. The tables and figures are in
`RESULTS.md`. Every box marked "Interpretation" is empty on purpose: it is to be written
by the author, in the author's own words, after reviewing `DECISIONS.md`.

## 1. Question and motivation

Material: `README.md` (research questions), `RESEARCH.md` sections 1 to 4.

> **Interpretation: to be written by the author.**
> Why this question interests me; what I expected before seeing results.

## 2. Data

Material: `DATA_CARD.md`; figure `figures/class_counts.png`.

> **Interpretation: to be written by the author.**
> What the cleaning and label tables say about the data; what the unlabelled share means.

## 3. Method

Material: `DECISIONS.md` (to be reviewed and marked accepted or changed), `MODEL_CARD.md`.

> **Interpretation: to be written by the author.**
> Which decisions I accept, which I changed and why.

## 4. RQ1: models against baselines

Material: `RESULTS.md` section RQ1; figures `model_comparison.png`, `per_class_f1.png`.

> **Interpretation: to be written by the author.**

## 5. RQ2: optimism from the split and from the day

Material: `RESULTS.md` section RQ2; figures `leakage_cv.png`, `generalisation.png`.

> **Interpretation: to be written by the author.**

## 6. RQ3: calibration and confusions

Material: `RESULTS.md` section RQ3; figures `reliability.png`, `confusion.png`; tables
`confusion_pair_stats.csv`, `error_examples.csv`.

> **Interpretation: to be written by the author.**
> Which classes are confused and what in the track statistics could explain it.

## 7. RQ4: feature groups

Material: `RESULTS.md` section RQ4; figures `permutation_importance.png`, `ablation.png`.

> **Interpretation: to be written by the author.**

## 8. Limitations and what I would do next

Material: `LIMITATIONS.md`, `RESEARCH.md` section 6.

> **Interpretation: to be written by the author.**

## 9. What I learned

> **To be written by the author.**

## Checklist before using this project in an application

- [ ] Read Tavakoli et al. 2022, Baeg and Hammond 2023 and Nielsen 2025 in full.
- [ ] Review all decisions in `DECISIONS.md` and mark each one.
- [ ] Rerun `make test` and `make demo`; if any decision changed, rerun `make experiment`.
- [ ] Write the interpretation boxes above.
- [ ] Check the statements in `RESEARCH.md` that are marked as inference.
