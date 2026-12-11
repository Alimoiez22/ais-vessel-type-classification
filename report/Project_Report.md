# Vessel-Type Classification

Recognising a ship's type from how it moves

**Ali Moiez** | Machine learning study, 2026

[Download as PDF](Project_Report.pdf) | [Repository](https://github.com/Alimoiez22/ais-vessel-type-classification)

I tested how well a ship's declared type can be predicted from its movement alone. The chosen model scores 0.619 on new ships from the same day, and a common way of testing would have made it look better than it is.

| 0.619 | 0.181 | 0.155 | 7 |
|---|---|---|---|
| macro-F1 on new ships, same day | speed-only rule | inflation from a random split | ship types |

## The problem

Movement might reveal what kind of ship is sailing. But if the same ship appears in both training and test, a model can look better than it is. I measured both.

## Results

Macro-F1 (the average score over the seven types, higher is better), on ships the model has never seen:

| Model | Same day | 7 November | 11 November |
|---|---:|---:|---:|
| Speed rule | 0.181 | 0.165 | 0.167 |
| Logistic regression | 0.443 | 0.330 | 0.344 |
| Random forest | 0.581 | 0.471 | 0.456 |
| **Gradient boosting (chosen)** | **0.619** | **0.448** | **0.468** |

- Splitting at random instead of by ship inflates the score by 0.155.
- On other days the score falls by another 0.15 to 0.17.
- Cargo ships and tankers are the types that movement cannot tell apart.
- The model was too sure of itself. Adjusting its confidence cut that error from 0.163 to 0.042.

## Charts

![Model scores on each test set](../docs/figures/model_comparison.png)

*Model scores on each test set*

![Predicted and declared ship types](../docs/figures/confusion.png)

*Predicted and declared ship types*

## Data

Three days of ship data: 26 October 2026 for development, and 7 and 11 November 2026 as tests on other days. Contains data from the Danish Maritime Authority.

## Tools

| Tool | What it does here | Why this one |
|---|---|---|
| DuckDB | Cleans the ship data and builds features in SQL | Handles a 3 GB file on a laptop with no server |
| Parquet | Stores the feature tables | Cleaning does not have to run again for each experiment |
| scikit-learn | Logistic regression, random forest, gradient boosting | One linear, one bagged and one boosted model on the same features. 612 training ships are too few for deep learning |
| SciPy, NumPy | Calibration and bootstrap intervals | Every score comes with a range |
| matplotlib | Figures | Made from the result files |
| pytest, ruff, mypy, GitHub Actions | Tests and CI | Tests fail if a forbidden column reaches the model |

## How I built it

1. **Clean three days** with the six rules from the warehouse project, rewritten for DuckDB. On the shared day, each rule removes exactly the same number of rows.
2. **Cut tracks into segments** of at most three hours.
3. **Build 34 movement features,** and keep out anything that gives the answer away.
4. **Split by ship,** so no ship is in both training and test.
5. **Choose the model on training ships only,** then read the test sets once. Each read is logged.
6. **Test on two later days** with ships the model has never seen.
7. **Check the confidence** of the model, and look at what it gets wrong.

## Problems found and how they were handled

| Problem | How it showed up | What fixed it |
|---|---|---|
| A random split flatters the model | Segments of the same ship land in both training and test, which raises macro-F1 by 0.155 | All splits are by ship, and the size of the error is reported as a result |
| Columns that give away the answer | Crews type in "engaged in fishing", and length or cargo nearly names the type | Only speed, course, position and time are used |
| Reporting rate reveals the equipment | Class A and Class B transponders report at different rates | Every ship is reduced to one report per minute |
| The model was too sure of itself | Its calibration error was 0.163 | Temperature scaling on validation ships brought it to 0.042 without changing any prediction |
| The search stopped at its edge | The first tuning run for logistic regression picked the largest value on offer | A larger value was added and tuning rerun, before any test set was read. The choice did not change |
| Ships can be identified | A plain hash of a nine-digit number can be reversed by trying them all | IDs in examples are salted and shortened, and the salt stays on my machine |

## Limits

- One region and three days in one season.
- Ship types are declared by the ships themselves and not verified.
- Some types are rare: 26 fishing vessels in training.
- Not meant for operational use.

## How this was built

Built with Claude Code from my written direction: the idea, questions, data source and method requirements. The assistant proposed the detailed design, wrote the code and documents and ran the experiments. I accepted the design decisions as a batch on 9 December 2026, without an item-by-item review.

---

Report drafted in December 2026 with an AI assistant (Claude) from this repository's documentation and result files.
