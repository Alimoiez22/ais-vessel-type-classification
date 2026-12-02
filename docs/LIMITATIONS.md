# Limitations

Read this before reading any result.

## Data

- **One region.** Danish waters, 53 to 59 N and 2 to 17 E, as received by the Danish shore
  stations. Traffic here is dense in ferries and short-sea cargo. Nothing is claimed for
  other waters.
- **Three days, one season.** One development day (26 October 2026) and two test days
  (7 and 11 November 2026). No summer traffic, when pleasure craft are far more common.
  Seasonal change is not covered.
- **Small classes.** The training set has 612 vessels; the smallest class (fishing) has 26
  in training and 9 in the same-day test set (`experiments/results/class_counts.csv`).
  Per-class numbers for small classes have wide intervals and should not be read as
  precise.
- **Self-declared, noisy label.** The target is the ship type the vessel itself broadcasts.
  It is not checked against any register. A "wrong" prediction may be a wrong label, and a
  "right" one may match a wrong declaration. The error rate of the label was not measured.
  The declared type almost never changes between days
  (`experiments/results/label_consistency.csv`), which shows that the field is stable, not
  that it is correct.
- **Unlabelled vessels are left out.** Vessels declaring "Other", "Undefined" or nothing
  are not in training or evaluation (counts in `label_summary.csv`). They may differ
  from labelled vessels in ways that matter.
- **Only vessels that moved.** A vessel with no segment of at least 30 minutes containing
  at least 10 reports at 1 knot or more is not in the study. That removes most vessels on
  any day (`segment_filter_log.csv`).
- **Coverage and time zone.** Reception depends on distance to shore stations. The files
  state no time zone; UTC is assumed.

## Design

- **The unit is a segment of at most three hours.** Results describe segments, with
  vessel-level results as a second view. Other window lengths were not tried.
- **Mixed "service" class.** Pilot boats, rescue craft, dredgers, naval and other vessels
  are one class. It is heterogeneous by construction.
- **High-speed craft are counted as passenger vessels.** An assumption, not checked.
- **Position is a feature.** The models can learn that certain routes belong to certain
  classes. The ablation shows results without position, but the main numbers include it.
- **Transponder class may leak in.** Reports are thinned to one per minute and report
  counts are not inputs, but slow Class B vessels report less often than that, which
  can still shape some features. A Class A only test is reported as a partial check.
- **Fixed thresholds.** Speed thresholds, the 30-minute gap, the 3-hour window and the
  one-minute grid were chosen once and not varied. Sensitivity to them was not measured.
- **Small hyperparameter search.** 10, 12 and 12 candidates. Better settings may exist.
- **Logistic regression is plain.** No transforms for skewed features, so the linear
  model is at a disadvantage against the tree models.
- **One split.** One seed for the vessel split. Variation between splits is partly visible
  in the cross-validation folds but was not studied with repeated outer splits.

## Statistics

- **Intervals are conditional on the sample.** The bootstrap resamples the vessels that
  were observed. It does not cover other days, seasons or regions.
- **Vessels are treated as independent.** Vessels of one operator or one ferry route
  behave alike; this dependence is ignored, so intervals are probably too narrow.
- **Permutation-importance brackets show permutation noise only**, not sampling
  uncertainty.
- **Expected calibration error is a rough measure** at this sample size and depends on the
  binning. Its bootstrap interval is a percentile interval of an estimator that is
  biased upwards in small samples, so the point estimate can sit at the low end of it.
- **Several models and sets are compared without correction for multiple comparisons.**

## Use

- **No operational use is claimed or tested.** The models must not be used to judge,
  flag or act on any vessel.
- **No comparison with published numbers is valid.** Class sets, regions, inputs and
  splits differ (`RESEARCH.md`).

## Ethics

AIS messages are broadcast openly by vessels for collision avoidance and are published by
the Danish Maritime Authority. They still describe the movements of identifiable vessels,
and small pleasure craft are often privately owned. This repository therefore contains no
raw AIS data and no vessel names, MMSI, IMO numbers or callsigns. Examples of single
segments use salted hashes as identifiers and positions rounded to whole degrees. The
project does not track or profile any individual named vessel.

## Process

- The design, code, literature search and documents were produced by an AI assistant
  (Claude Code) in one working session on 2 December 2026, from the author's written
  brief. The decisions in `DECISIONS.md` await the author's review.
- The literature was read mostly at abstract level; `RESEARCH.md` marks which.
- The interpretation of the results has not been written. That is the author's part.
