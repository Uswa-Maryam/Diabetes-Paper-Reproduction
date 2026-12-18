# Diabetes Prediction - Reproduction of Panda et al. (IJ-AI 2022)

Paper: *Prediction of diabetes disease using machine learning algorithms*
(Int. J. Artif. Intell., Vol. 11, No. 1, 2022, pp. 284-290). Dataset: Pima Indians Diabetes (768 x 9).
Models: Gradient Boosting, Logistic Regression, SVM, KNN.

## Project layout
| Path | Purpose |
|---|---|
| `Code/common.py` | Shared paths, cleaning, **one stratified 75/25 split (seed 42)**, model + grid definitions |
| `Code/eda.py` | Correlation heatmap, boxplots, class balance, processed dataset |
| `Code/diabetes_prediction.py` | Day 3 baseline (raw data, default models) |
| `Code/experiment_b.py` | B: zeros -> NaN, median imputation, scaling |
| `Code/experiment_c.py` | C: grid-search tuning (5-fold CV on training data only) |
| `Code/experiment_d.py` | D: feature selection (SelectKBest) + tuning |
| `Code/evaluation_c.py` | Day 4: metrics, confusion matrices, comparison with the paper (reads best params from C) |
| `Code/day5_reproducibility.py` | Day 5: 10 different splits, mean +/- std |
| `Code/paper_faithful.py` | **New:** literal re-creation of the paper's setup + proof its 81% is a lucky split |
| `Code/repeated_cv.py` | **New:** headline results - 5x10 repeated CV, nested-CV tuning, corrected paired t-tests |
| `Code/experiment_e_recall.py` | **New:** improving recall (class weights, threshold tuning) |
| `Code/run_all.py` | Runs everything in order |
| `Report/` | Final report (`Final_Report.md`, plus the original Word report) |
| `Results/` | All CSVs and figures |

## How to run
```
pip install -r requirements.txt
python Code/run_all.py        # everything, ~15-20 min (nested CV is the slow part)
```
or run any script individually from the project root. Run `experiment_c.py` before
`evaluation_c.py` and `day5_reproducibility.py` (they read its best parameters).

## Conventions (so results are comparable)
- Every single-split experiment uses `train_test_split(test_size=0.25, random_state=42, stratify=y)`.
- All metrics are in **percent**; precision/recall/F1 are for the diabetic class.
- Imputation and scaling are inside sklearn `Pipeline`s, so they are fitted on training data only.
