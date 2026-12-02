# Related work, the gap, and what it means for the design

Status: literature search done by an AI assistant (Claude) on 2 December 2026. Every
reference below was opened at its official record on that day (Crossref, publisher, PMLR,
JMLR, CEUR-WS, arXiv, itu.int). For each paper the text says how much of it was read:
"abstract" or "full text". Nothing is stated about a paper beyond what was read.
BibTeX entries are in `references.bib`. The author should read the three closest papers
(Tavakoli 2022, Baeg and Hammond 2023, Nielsen 2025) in full before relying on this page.

This project is a small, careful replication-style study. It does not propose a new
method. The task, the features and the models all exist in the literature below.

## 1. The task in the literature

Predicting the ship type from AIS tracks is an established problem.

| Reference | Read | Data | Classes | Inputs | Models | Split, as reported | Headline number, as reported |
|---|---|---|---|---|---|---|---|
| Sheng et al. 2018 [sheng2018ship] | abstract | "real" AIS, region not stated | 2 (fishing, cargo) | features of sub-trajectories | logistic regression | not stated in the abstract | not stated in the abstract |
| Kraus et al. 2018 [kraus2018ship] | abstract | terrestrial and satellite AIS | 5 (cargo, tanker, passenger, fishing, other) | behaviour, geography, time of day; effect of vessel dimensions analysed | not stated in the abstract | not stated in the abstract | not stated in the abstract |
| Wang et al. 2021 [wang2021multi] | abstract | global satellite AIS | 4 (passenger, cargo, fishing, tanker) | static and dynamic AIS information | random forest, 1D-CNN, Bi-GRU, XGBoost, stacked | not stated in the abstract | accuracy 0.9010, F1 0.9019 |
| Yang et al. 2022 [yang2022ship] | abstract | one month, open water, ports, rivers, lakes | not stated in the abstract | trajectory images coded by speed and manoeuvre state | CNN | not stated in the abstract | not stated in the abstract |
| Sun et al. 2022 [sun2022hierarchical] | full text | worldwide AIS 2015 with World Port Index | 4 (cargo, fishing, oil, passenger) | sequence of port stays | RNN with attention; classic baselines | ratio and grouping not stated; training and test periods overlap in May 2015 | "over 80%" accuracy |
| Tavakoli et al. 2022 [tavakoli2022study] | full text (partly) | NOAA Marine Cadastre, 26 to 30 June 2019, Pacific coast of North America, 5,479 trajectories | 6 types, studied as 57 classification problems | geometric and kinematic movement descriptors | random forest, 500 trees | out-of-bag error, no held-out split | out-of-bag error from 0.0465 (sailing against cargo) to 0.368 (cargo against tanker, geometric only) |
| Yan et al. 2022 [yan2022ship] | full text | global satellite AIS, one year, 18,200 samples | 5 (cargo, tanker, fishing, passenger, tug) | 6 static size features and 7 behaviour features | SVM, random forest | 200 test samples per class; random or grouped not stated | accuracy 92.70% with all features, 73.10% with size features only |
| Baeg and Hammond 2023 [baeg2023ship] | full text (text extraction) | DMA, 5 days in November 2022, 1,298 trajectories, one per MMSI | 4 (cargo, fishing, passenger, tanker) | 39 features: sketch-recognition shape features, geography, ship appearance | J48, random forest, random tree, logistic, MLP (WEKA) | 10-fold cross-validation | accuracy 84.05% (random forest) |
| Huang et al. 2024 [huang2024ship] | abstract | Changhua wind farm channel, Taiwan | 4 cargo sub-types | ship geometry and trajectory behaviour | eight algorithms; XGBoost and random forest best | not stated in the abstract | about 97% accuracy |
| Nielsen 2025 [nielsen2025machine], preprint | full text | DMA, 22 to 30 January 2025, Bornholm Strait, 1,910 trajectories | 5 (cargo, tanker, passenger, high-speed craft, fishing) | 31 features: kinematic, temporal, geospatial, and ship size from the AIS A/B/C/D fields | random forest and others, SMOTE | train and test grouped by MMSI, stratified 5-fold CV | test accuracy 92.15%, macro-F1 93.27%; test set has 12 fishing and 20 high-speed trajectories |

Adjacent work, not ship-type classification: de Souza et al. 2016 [desouza2016improving]
detect fishing activity per gear type from satellite AIS (full text read), and Kroodsma et
al. 2018 [kroodsma2018tracking] map global fishing effort from AIS (abstract read).
Surveys of AIS data use: Tu et al. 2018 [tu2018exploiting] and Yang et al. 2019
[yang2019how] (bibliographic records only; content not read).

The numbers in the last column cannot be compared with each other or with this project:
regions, class sets, units, inputs and splits all differ. (This is a judgement from the
differing set-ups, not a statement found in the papers.)

## 2. What is known about the label

The ship type in AIS is static data entered by people on board or at installation. Harati-
Mokhtari et al. 2007 [haratimokhtari2007automatic] is the standard reference for human
error in AIS data (abstract read; the abstract gives no error rate for the ship-type
field). The DMA's AIS data management policy says the authority does not guarantee that
the transmitted data are correct (page opened 2 December 2026). The AIS technical
standard is ITU-R M.1371 [itu2026m1371]; version 6 (February 2026) is the one in force.
Only its title, version and status were checked, not its ship-type table or its reporting
intervals.

## 3. What the read papers leave open

Each point names the papers it rests on. Where it is an inference, it says so.

1. **Movement only.** Most studies mix movement with static size fields. Yan 2022 uses
   length and width; Huang 2024's compact model uses three geometry features; Wang 2021
   uses static and dynamic information; Baeg and Hammond 2023 include ship appearance
   features; Nielsen 2025 uses ship-shape attributes from the A/B/C/D fields and names one of
   them (the bridge-position ratio) among its most discriminative features. Tavakoli 2022 is the clearest movement-only study among
   those read. Size fields are declared by the same people who declare the type.
2. **How vessels are separated between training and test is often not reported.** Not
   stated in the full texts of Yan 2022 and Sun 2022, and not in the abstracts of five
   others. Tavakoli 2022 uses out-of-bag error. Nielsen 2025 (a preprint) is the one
   explicit vessel-grouped split found; Baeg and Hammond 2023 have one trajectory per
   MMSI, which makes their folds vessel-disjoint in effect (inference). No paper read
   measures how much a random split would have changed its result.
3. **Calibration** of the predicted probabilities is not reported in any of the six papers
   read in full. For abstract-only papers this is unknown.
4. **Uncertainty.** The full texts report point estimates; Nielsen 2025 adds
   cross-validation standard deviations. No bootstrap intervals were found. With 12 test
   trajectories in a class, as in Nielsen 2025, this matters. ("Rare" is an inference from
   six full texts.)
5. **Label noise** is acknowledged in general but not quantified in the classification
   papers read (inference).

General method references for these points: leakage in machine-learning-based science
[kapoor2023leakage]; cross-validation for data with group structure [roberts2017cross];
calibration [niculescu2005predicting; guo2017calibration]; permutation importance
[breiman2001random]; the bootstrap [efron1994introduction]. Tools: scikit-learn
[pedregosa2011scikit] and DuckDB [raasveldt2019duckdb].

## 4. Where this project sits

It does not claim to be first at anything. Two studies already use DMA data (Baeg and
Hammond 2023; Nielsen 2025), and one already groups by MMSI (Nielsen 2025). What this
project adds is narrow:

- inputs restricted to movement, with tests that keep identity and declared size out;
- the same models scored under a random segment split and under a vessel-grouped split, so
  the optimism of the first is measured, not assumed;
- a test on other days, split into vessels the model has seen and vessels it has not;
- intervals from a bootstrap over vessels, paired model comparisons, and calibration before
  and after temperature scaling;
- trivial baselines next to every model.

## 5. Design choices that follow

| Finding above | Choice in this project |
|---|---|
| Size fields come from the same source as the label | Only speed, course, position and time are read after the first SQL step; forbidden inputs are tested (`tests/test_leakage.py`) |
| Splits are often unreported | Main split grouped by vessel; random split run on purpose for comparison (RQ2) |
| Accuracy is the usual headline while classes are unbalanced | Macro-F1 is the main metric, balanced accuracy and per-class results next to it |
| Point estimates only | Vessel bootstrap intervals and paired differences |
| No calibration reported | Reliability curves and expected calibration error, temperature scaling fitted on validation vessels (RQ3) |
| Tree ensembles usually win | Random forest and gradient boosting are included, with logistic regression and three trivial baselines for scale |
| Importance is mostly impurity-based where reported (one supported example: Nielsen 2025) | Grouped permutation importance and group ablation (RQ4) |

## 6. Threats to validity

- **Label validity.** The target is the declared type. Errors in it lower the measured
  scores and can also raise them if a wrong declaration goes with typical behaviour of the
  declared class. Not measured here.
- **Residual identity leakage.** Position features let a model learn "vessels at this
  place are ferries". That is movement, but it ties results to the region and to routes.
  The ablation without spatial features shows how much rests on it.
- **Transponder class.** Class A and B report at different rates, and the class goes with
  ship type. Reports are reduced to one per minute and report counts are not inputs, but
  slow Class B vessels still report less often than once a minute, so some signal may
  remain. A Class A only test is reported as a check.
- **Selection.** Only vessels that moved are in the study. Results say nothing about
  moored vessels.
- **Dependence.** Segments of one vessel are not independent. The split and the bootstrap
  work on vessels for that reason. Vessels of one operator or one route are still alike;
  this is not controlled.
- **Time.** Three days in one season. The different-day sets are 12 and 16 days after the
  development day; seasonal change is not covered.
- **Multiple looks.** Model settings were chosen on training vessels only, and the test
  sets were read once (`experiments/results/test_access_log.csv`). The different-day sets
  were prepared (cleaned, counted) before the final run but not scored.
- **External validity.** One region with dense ferry traffic. No claim for other waters.

## 7. Leads that were not verified and are not cited

- A claim that Kroodsma et al. 2018 classify vessel type with a convolutional network:
  seen only in search snippets; the abstract does not say it; full text not opened.
- The model and region of Kraus et al. 2018 (random forest, German Bight): from a
  secondary source only.
- Ginoulhac et al. 2019, two radar-conference papers on target recognition from AIS
  kinematics: bibliographic records confirmed, abstracts not read, so not cited.
- Duan et al. 2022, semi-supervised vessel trajectory classification (Ocean and Coastal
  Management): bibliographic record confirmed, abstract seen only as a snippet, so not
  cited.
- Ferreira et al. 2023 and Cheng et al. 2023 on vessel-type classification: seen in a
  reference list and as a preprint record; not opened.
- An attribution sentence for DMA data on a "conditions for the use of data" page: the
  page returned an error on 2 December 2026; wording seen only in a search snippet.
