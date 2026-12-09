# Write-up outline

An outline for the author's written account of the project. The tables and figures are in
`RESULTS.md`. On 2026-12-09 Claude drafted boxes 2 to 8 from the results; each is marked as not yet
reviewed by the author. Boxes 1 and 9 are the author's own and are still open.

## 1. Question and motivation

Material: `README.md` (research questions), `RESEARCH.md` sections 1 to 4.

> **Interpretation: to be written by the author.**
> Why this question interests me; what I expected before seeing results.

## 2. Data

Material: `DATA_CARD.md`; figure `figures/class_counts.png`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** The label is what each crew declared, and vessels declaring "Other", "Undefined" or nothing are left out, so the study covers only vessels that labelled themselves into one of seven classes. Classes are very unequal (26 fishing vessels in training against hundreds of cargo vessels), which is why macro-F1 and a vessel bootstrap are used: a model could score high accuracy by getting cargo right and every small class wrong.

## 3. Method

Material: `DECISIONS.md` (to be reviewed and marked accepted or changed), `MODEL_CARD.md`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** The author accepted all 48 design decisions as a batch on 2026-12-09, on Claude's recommendation, without an item-by-item review. The choices that carry the study are the vessel-grouped split, the tests on two other days, and leaving identity and size fields out of the inputs.

## 4. RQ1: models against baselines

Material: `RESULTS.md` section RQ1; figures `model_comparison.png`, `per_class_f1.png`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** All three models beat the baselines by a wide margin. On new vessels of the same day, gradient boosting reaches macro-F1 0.619 [0.536, 0.681] against 0.181 for the speed rule; random forest is close (0.581). Per class, passenger, fishing and pleasure/sailing are recognised well (F1 0.73 to 0.77), while tanker (0.38) and tug/towing (0.39) are weak.

## 5. RQ2: optimism from the split and from the day

Material: `RESULTS.md` section RQ2; figures `leakage_cv.png`, `generalisation.png`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** Both kinds of optimism are large. A random split of segments, with the same vessel on both sides, inflates cross-validated macro-F1 by 0.155 [0.121, 0.187] against a vessel-grouped split. Moving from the same day to other days costs another 0.15 to 0.17 for gradient boosting (0.619 to 0.448 and 0.468), and on other days random forest and gradient boosting are no longer separated.

## 6. RQ3: calibration and confusions

Material: `RESULTS.md` section RQ3; figures `reliability.png`, `confusion.png`; tables
`confusion_pair_stats.csv`, `error_examples.csv`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** Gradient boosting is over-confident as trained (expected calibration error 0.163 on same-day test vessels); temperature scaling fitted on validation vessels brings it to 0.042, but on the other days the error after scaling is still about 0.10, so calibration also degrades with the day. The main confusion is cargo against tanker (80 cargo segments predicted as tanker, 87 tanker segments as cargo): both are large, slow merchant ships on similar routes, and movement alone barely separates them.

## 7. RQ4: feature groups

Material: `RESULTS.md` section RQ4; figures `permutation_importance.png`, `ablation.png`.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** Kinematic features (speed and course statistics) matter most: shuffling them costs about 0.38 macro-F1 for gradient boosting, and spatial features come second (0.165). Track shape, stops and time of day add little once the others are present. The ablation agrees: dropping kinematic or spatial features lowers macro-F1 by 0.07 to 0.08, dropping shape changes nothing measurable. The spatial result means part of the skill is "where the ship sails", which may not transfer to another region.

## 8. Limitations and what I would do next

Material: `LIMITATIONS.md`, `RESEARCH.md` section 6.

> **Draft interpretation (Claude, 2026-12-09), not yet reviewed by the author.** The biggest limitation is scope: one region, three autumn days, and small classes, so the weak classes rest on few vessels. Next steps would be more days across seasons, a second region to test the spatial features, and a check of declared types against a registry for a sample of vessels.

## 9. What I learned

> **To be written by the author.**

## Checklist before using this project in an application

- [ ] Read Tavakoli et al. 2022, Baeg and Hammond 2023 and Nielsen 2025 in full.
- [x] Decisions in `DECISIONS.md` accepted as a batch on 2026-12-09 (not item by item).
- [ ] Rerun `make test` and `make demo`; if any decision changed, rerun `make experiment`.
- [ ] Write the interpretation boxes above.
- [ ] Check the statements in `RESEARCH.md` that are marked as inference.
