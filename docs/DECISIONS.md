# Decision log

Every design decision of the project, with its reason and where it lives in the code.
All of them were **proposed by Claude (AI assistant) on 2 December 2026; author to review**.
None has been accepted by the author yet. To change one: edit the file named in the row,
rerun `make experiment`, and note the change here. A change made after the test sets were
read must say so, because it turns the test sets into tuning data.

Status values to use after review: *accepted by author (date)*, *changed by author (date)*.

## Scope and data

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 1 | Study vessel-type classification from movement only, as a replication-style study | A known problem with public data; lets evaluation quality be the contribution. See `RESEARCH.md` | A new method; a deep model | README | proposed by Claude, author to review |
| 2 | Development day 26 Oct 2026; other days 7 Nov (Saturday) and 11 Nov (Wednesday) 2026 | 26 Oct is the day already checked in the sibling project. The other two are at least 12 days later, one weekend day and one weekday. Fixed before any model was fitted | More training days; a random day | `config/params.yaml` | proposed by Claude, author to review |
| 3 | Train on the development day only | Keeps the same-day and different-day questions separate. Cost: few vessels in small classes (26 fishing vessels in training) | Pool three days and split by vessel | `experiment.py` | proposed by Claude, author to review |
| 4 | Reuse the six cleaning rules of `ais-mobility-warehouse`, rewritten for DuckDB | Rules already justified and reviewed there. Check: on 26 Oct every rule removes exactly the same number of rows as in that project | New rules | `sql/01_clean.sql`, `cleaning_log.csv` | proposed by Claude, author to review |
| 5 | Timestamps are treated as UTC | The DMA pages state no zone; same assumption as the sibling project | Danish local time | `sql/01_clean.sql` | proposed by Claude, author to review |
| 6 | Raw files are not committed; a manifest with URL, size and SHA-256 is | The DMA pages state no explicit licence | Commit a sample of real rows | `data/manifest.json` | proposed by Claude, author to review |

## Label

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 7 | Label = most frequent declared ship type of the vessel on that day | Static fields can vary between reports; same rule as the sibling project (its decision 15) | First or last value | `sql/02_segments.sql` | proposed by Claude, author to review |
| 8 | Seven classes: cargo, tanker, passenger, fishing, tug/towing, pleasure/sailing, service | The classes used most often in prior work, plus two that are common in Danish waters. Each has at least 44 moving vessels on the development day | Four classes as in several papers; keep every DMA type | `config/classes.yaml` | proposed by Claude, author to review |
| 9 | "HSC" (high-speed craft) is mapped to passenger | In these waters high-speed craft are mostly fast ferries. This is an assumption; it was not checked vessel by vessel | Own class (18 moving vessels on the development day); drop | `config/classes.yaml` | proposed by Claude, author to review |
| 10 | "service" groups Pilot, SAR, Law enforcement, Port tender, Dredging, Military, Diving, Anti-pollution, Medical | Each is too small alone. The group is mixed in behaviour, which makes it a hard class by construction | Drop them; separate classes | `config/classes.yaml` | proposed by Claude, author to review |
| 11 | "Other", "Undefined", "Reserved", "Spare", "WIG", "Not party to conflict" and missing types are unlabelled and left out | They carry no usable meaning. The number left out is reported | A class "other" (it would be defined by what crews did not fill in) | `config/classes.yaml`, `label_summary.csv` | proposed by Claude, author to review |
| 12 | The label is never called ground truth | It is self-declared and unverified | | all docs | proposed by Claude, author to review |

## Unit of analysis and features

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 13 | One sample = one track segment: a trip (30-minute gap rule) cut into windows of at most 3 hours | A vessel then has several samples per day, which is what makes the random-against-grouped comparison (RQ2) possible. With one sample per vessel and day the two splits would be the same | Vessel-day; whole trips of any length | `sql/02_segments.sql` | proposed by Claude, author to review |
| 14 | Vessel-level results are also reported (mean log-probability over a vessel's segments) | Segment-level scores give more weight to vessels with many segments | Majority vote | `metrics.py` | proposed by Claude, author to review |
| 15 | Downsample to one report per vessel and minute before computing features | Class A and Class B transponders report at different rates. The rate is not movement and would reveal the transponder class | Keep all reports; resample by interpolation | `sql/02_segments.sql` | proposed by Claude, author to review |
| 16 | Keep a segment only if it has at least 20 reports, 30 minutes, and 10 reports at 1 kn or more | "Movement only" is undefined for a vessel that does not move. Counts of what is dropped are in `segment_filter_log.csv` | Keep moored segments as a class of their own problem | `config/params.yaml` | proposed by Claude, author to review |
| 17 | Inputs use only speed over ground, course over ground, position and time | Navigational status is typed in by the crew ("engaged in fishing", "sailing") and would leak the label. Heading and rate of turn are missing more often on small transponders, so their availability would reveal the equipment | Use heading and rate of turn | `features.py`, `tests/test_leakage.py` | proposed by Claude, author to review |
| 18 | Reported speeds above 60 kn are treated as missing; missing speed falls back to the speed implied by positions | Same threshold as cleaning rule 6; a reported speed that the positions cannot support is not used | Drop such reports | `sql/02_segments.sql` | proposed by Claude, author to review |
| 19 | Fixed speed thresholds: stopped below 0.5 kn, under way from 1 kn (course features), slow 0.5 to 3 kn, fast from 15 kn | Simple round numbers; not tuned on any data | Tune them; per-class thresholds | `sql/02_segments.sql` | proposed by Claude, author to review |
| 20 | 34 features in five groups: kinematic 16, shape 6, stops 3, spatial 6, temporal 3 | Follows the descriptor families in Tavakoli et al. 2022 and Nielsen 2025, without size fields | Fewer hand-picked features; learned features | `features.py` | proposed by Claude, author to review |
| 21 | Position (latitude, longitude) is allowed as a feature group | Where a vessel sails is movement. It ties the model to the region, so results are also given without it (ablation) | Exclude position | `features.py`, `ablation.csv` | proposed by Claude, author to review |
| 22 | "Dark hours" are 16:00 to 06:00 by the clock of the file | A fixed clock rule that needs no sun-position calculation; it is only roughly night at this latitude and season | Compute sun elevation | `sql/02_segments.sql` | proposed by Claude, author to review |

## Splits and evaluation

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 23 | Vessels of the development day are split 60/20/20 into train, validation, test, stratified by class, seed 20261202 | Grouping by vessel prevents the same ship on both sides (Kapoor and Narayanan 2023; Roberts et al. 2017) | Cross-validation only | `splits.py` | proposed by Claude, author to review |
| 24 | Different-day sets are split into "new vessels" (not in train or validation) and "training vessels" | Separates "another day" from "another ship" | One pooled different-day set | `experiment.py` | proposed by Claude, author to review |
| 25 | The test sets are read by one command (`final`), after all choices are fixed; each read is written to `test_access_log.csv` | So that the test numbers are not tuned on | Trust | `experiment.py` | proposed by Claude, author to review |
| 26 | Main metric macro-F1; also balanced accuracy, accuracy, per-class precision and recall, confusion matrix | Classes are unbalanced (237 cargo against 26 fishing vessels in training) | Accuracy | `metrics.py` | proposed by Claude, author to review |
| 27 | Macro averages run over classes that have at least one true sample in the set | Avoids dividing by classes that are absent from a bootstrap resample | Fixed seven classes always | `metrics.py` | proposed by Claude, author to review |
| 28 | 95% percentile intervals from 2,000 bootstrap resamples of vessels | Segments of one vessel are dependent; the vessel is the independent unit | Resample segments; normal approximation | `metrics.py` | proposed by Claude, author to review |
| 29 | Model comparisons are paired: both models are scored on the same resamples | The difference has a much narrower interval than two separate intervals suggest | McNemar test on segments (ignores dependence) | `paired_differences.csv` | proposed by Claude, author to review |
| 30 | RQ2 part 1 compares stratified random 5-fold CV over segments with stratified vessel-grouped 5-fold CV, 3 repeats, on the training vessels | Same data, same models, only the fold construction differs | Compare on the test set (would read it twice) | `experiment.py` (`stage_leakage`) | proposed by Claude, author to review |

## Models

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 31 | Baselines: majority class, stratified random, and a speed rule (a tree with seven leaves on median speed) | A model is only interesting by how far it is above something trivial | No baselines | `models.py` | proposed by Claude, author to review |
| 32 | Models: multinomial logistic regression (standardised inputs), random forest (300 trees), scikit-learn histogram gradient boosting | One linear, one bagged, one boosted; all on the same features | LightGBM, XGBoost; deep sequence models | `models.py` | proposed by Claude, author to review |
| 33 | No deep learning | 612 training vessels do not support it, and the question is about evaluation | CNN or RNN on raw tracks | | proposed by Claude, author to review |
| 34 | Fixed candidate lists: 10 for logistic regression, 12 for random forest, 12 (sampled with the seed) for gradient boosting; chosen by grouped 5-fold CV macro-F1 on training vessels | Small, stated in advance, cheap on two threads. One change was made: a first tuning run with 8 logistic-regression candidates (C up to 10) chose the largest C, so C = 100 was added and tuning was rerun; the choice stayed at C = 10 (`cv_results.csv`; the first run is in the git history). This happened before the validation and test vessels were used for anything | Larger random search; Bayesian search | `models.py`, `cv_results.csv` | proposed by Claude, author to review |
| 35 | Class weighting ("balanced" or none) is a tuned setting | It trades majority-class accuracy for minority-class recall and affects calibration | Always balanced; resampling such as SMOTE | `models.py` | proposed by Claude, author to review |
| 36 | Logistic regression gets no feature transforms beyond imputation and scaling | Keeps the linear model plain. Skewed features (distances, counts) are a known handicap for it | Log transforms, splines | `models.py` | proposed by Claude, author to review |
| 37 | Final models are fitted on the training vessels only, not refitted on train plus validation | Validation vessels are needed untouched for calibration and permutation importance | Refit on both after calibration | `experiment.py` | proposed by Claude, author to review |

## Calibration and interpretation

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 38 | Calibration by temperature scaling, one number per model, fitted on validation vessels | One parameter is hard to overfit on 205 validation vessels; it leaves the predicted class unchanged (Guo et al. 2017) | Isotonic or Platt scaling per class | `calibration.py` | proposed by Claude, author to review |
| 39 | Expected calibration error of the top class, 10 equal-width bins, with a vessel bootstrap interval (500 resamples) | The common definition; the interval shows how rough it is at this sample size | Class-wise ECE; adaptive bins | `metrics.py` | proposed by Claude, author to review |
| 40 | Grouped permutation importance on validation vessels, 30 repeats, all features of a group shuffled together | Features inside a group are strongly correlated; shuffling one at a time would understate them | Per-feature importance; impurity importance | `experiment.py` | proposed by Claude, author to review |
| 41 | Group ablation by grouped CV on training vessels: drop one group, and use one group alone, with paired vessel-bootstrap intervals | Permutation asks what a fitted model uses; ablation asks what is needed | SHAP values | `experiment.py` (`stage_ablation`) | proposed by Claude, author to review |
| 42 | Error analysis: up to three most confident errors per declared class and the five largest confusions with median track statistics | Concrete cases without publishing vessel identities | Maps of single tracks (would identify vessels) | `error_examples.csv`, `confusion_pair_stats.csv` | proposed by Claude, author to review |
| 43 | Vessel identifiers in examples are salted SHA-256 hashes cut to 10 characters; positions are rounded to whole degrees; the salt stays on the local machine | An unsalted hash of a nine-digit number can be reversed by trying all numbers | Show MMSI | `experiment.py` (`hashed_id`) | proposed by Claude, author to review |
| 44 | A Class A only test is reported as a supplement | Checks how much of the score could rest on Class B reporting patterns (decision 15) | Train separate models per transponder class | `test_metrics.csv` | proposed by Claude, author to review |

## Engineering

| # | Decision | Reason | Alternatives | Where | Status |
|---|---|---|---|---|---|
| 45 | DuckDB for preparation, capped at 2 threads and 3 GB; feature tables cached as Parquet | No server is needed; one day (about 3 GB of CSV) took between 81 and 115 seconds on the author's laptop as printed by the prepare step (not a benchmark); the cap leaves the machine usable | PostgreSQL as in the sibling project; pandas | `prepare.py` | proposed by Claude, author to review |
| 46 | Every number in the docs is written by code to `experiments/results/` and copied by `report.py` | No hand-typed results | Notebook outputs | `report.py` | proposed by Claude, author to review |
| 47 | Tests and the demo use synthetic data in the DMA layout with fictitious dates (2001) | No real data in the repository; behaviour with known answers can be checked | A sample of real rows | `synthetic.py`, `tests/` | proposed by Claude, author to review |
| 48 | Interpretation is left to the author | The assistant produced method, code, tables and figures. What the results mean is the author's part | | `WRITEUP_OUTLINE.md` | proposed by Claude, author to review |
