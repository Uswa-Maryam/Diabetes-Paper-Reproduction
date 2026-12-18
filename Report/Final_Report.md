# Reproduction and Critical Review of "Prediction of Diabetes Disease Using Machine Learning Algorithms"

Paper: M. Panda, D. P. Mishra, S. M. Patro, S. R. Salkuti, *Int. J. Artif. Intell. (IJ-AI)*, Vol. 11, No. 1, pp. 284-290, 2022.
Dataset: Pima Indians Diabetes (768 patients, 8 features, 268 diabetic / 500 non-diabetic).

---

## 1. Summary

1. **The paper's results can be re-created, but only on one particular split.** With raw data, default models and an unstratified 75/25 split at `random_state=0` we get 80.73 / 80.21 / 77.08 / 75.52% (Gradient Boosting / Logistic Regression / SVM / KNN). The paper reports 81.25 / 80.73 / 80.21 / 78.13%. Gradient Boosting and Logistic Regression are within 0.5 points. SVM and KNN are 3.1 and 2.6 points lower, so this is a close match on the top two models, not an exact reproduction. We cannot prove the authors used seed 0, because the paper never states one.
2. **Those numbers are a favourable draw, not the models' real performance.** Over 300 random splits the same models average 75.6% (GB), 77.3% (LR), 75.7% (SVM), 71.7% (KNN), with a standard deviation of about 2.7 points. A result of 80.2% or more occurs in 5% of splits for GB and 13% for LR.
3. **Our honest estimate is about 76-77% accuracy.** Repeated cross-validation, including nested CV for tuned models, puts the tuned models between 74.9% and 76.6%, and Gradient Boosting, Logistic Regression and SVM within 1.5 points of each other in every setup. Those differences are not statistically significant.
4. **We could not raise accuracy, and we do not claim to.** Preprocessing, tuning and feature selection change accuracy by less than the noise. This is expected: on this dataset accuracy plateaus around 77%.
5. **We did improve what matters clinically: recall.** The paper's models miss 40-50% of diabetic patients. Class weighting or threshold tuning lifts recall from about 55-59% to 71-80%, in exchange for 1-5 points of accuracy and some precision.

---

## 2. What the paper did

- 768 instances, 9 columns (from Kaggle). Pre-processing is described as "null values are checked and removed", although the dataset has no nulls. Its missing values are encoded as zeros.
- EDA: correlation matrix, boxplots, outcome distribution. "Feature selection" is mentioned but never described.
- One train/test split, 25% test (576 / 192 patients). No random seed, no cross-validation, no hyperparameters, no scaling stated.
- Four classifiers: Gradient Boosting, Logistic Regression, SVM, KNN. Table 1 reports accuracy, precision, recall and F1 for each (GB best at 81.25%).

From Table 1 we can infer the test set. Recall 0.629 = 39/62 means the test set holds 62 diabetic patients. Accuracy 81.25% = 156/192. This is important: our original `random_state=42` split has 69 diabetic patients in the test set, so it is a different split from the paper's.

---

## 3. Problems found in the paper

**Methodology**

| # | Problem | Why it matters |
|---|---|---|
| 1 | A single train/test split, no seed, no CV, no confidence interval | With 192 test patients one split has a standard error of about 3 points. We measured 68-83% (GB) across splits with the same setup. The 81% headline is one draw. |
| 2 | Ranking claimed from 0.5-3 point gaps | GB vs LR vs SVM differences are far below the noise; our corrected paired t-tests give p = 0.30-0.84 between these three. The conclusion that GB "works well for this type of dataset" is not supported. |
| 3 | Zeros are never handled | Insulin has 374 zeros, SkinThickness 227, BloodPressure 35, BMI 11, Glucose 5. These are missing measurements. The paper says null values were "removed", which is not what the data contains. |
| 4 | Hyperparameters, scaling and feature selection not reported | Even the authors' own setup cannot be reproduced exactly. SVM and KNN need scaling; whether they used it is unknown. |
| 5 | Accuracy as the headline on an imbalanced set (65/35) | Always predicting "no diabetes" gives 65%. Recall of 52-63% means 37-48% of diabetic patients are missed, which is the clinically costly error. |
| 6 | Unsupported claims | "KNN minimises processing time" and "SVM deals with a wide number of functions in a better way" are never tested. No timing is reported. |

**Errors and inconsistencies in the text**

- Class split is given as "66.10% don't have diabetes and 34.90% have" (sums to 101%); Figure 2 says 65.10%. The true figure is 500/768 = 65.1%.
- The conclusion says the best result is from "gradient descent"; the model used is gradient boosting.
- Text vs figures disagree: the text gives GB recall 0.63 and F1 about 0.70, the Figure 5/6 tables show 0.61 and 0.68.
- The text says the dataset has "8 rows being instances"; it means 8 feature columns.
- The definitions of false positive and false negative in Section 2 are muddled (FN is described as "patients have no disease" predicted by the model).
- Section 2.3 says the last step "compares all the precision" to choose the best algorithm, while accuracy is used elsewhere.

---

## 4. What we did and why

### 4.1 Original work (Days 1-5), kept
| Step | What | Why |
|---|---|---|
| EDA (`eda.py`) | Heatmap, boxplots, class balance, zeros to NaN | Understand the data and expose the hidden missing values |
| Baseline (`diabetes_prediction.py`) | Four default models on raw data | The closest thing to the paper's setup |
| Experiment B | Zeros to NaN, median imputation, scaling inside pipelines | Fix problem 3 above without data leakage |
| Experiment C | GridSearchCV, 5-fold, training data only | Tune hyperparameters properly; test set touched once |
| Experiment D | SelectKBest + tuning | Test the paper's mention of feature selection |
| Day 4 | Precision, recall, F1, confusion matrices, comparison with paper | Same metrics as the paper's Table 1 |
| Day 5 | 10 different splits, mean +/- std | Show the split-to-split spread |

### 4.2 Review fixes
| Issue found in our own code | Fix | Why |
|---|---|---|
| Baseline, B, C, D used an unstratified split; Day 4 and Day 5 used a stratified one, so tables were not comparable | One shared split in `common.py`: 75/25, `random_state=42`, stratified. All experiments rerun | Results must be comparable and class ratios kept in both sets |
| Day 4 / Day 5 had hard-coded hyperparameters that did not match `experiment_c_best_parameters.csv` (which came from the unstratified run) | They now read the best parameters from the Experiment C output file | Single source of truth; no silent drift |
| Paths `dataset` / `results` in lower case | Use `Dataset` / `Results` through `common.py` | Crashes on Linux/macOS otherwise |
| Duplicate prints in the baseline | Removed | Cosmetic |
| Metrics mixed percent (Day 3-D) and fractions (Day 4-5) | Everything in percent | Avoid mis-reading the comparison with the paper |
| Hyperparameter grids duplicated | Grids live in `common.py`, used by Experiment C and nested CV | Same search space everywhere |
| Unpinned requirements, incomplete README | Updated; added `run_all.py` | Reproducibility |

Note on the earlier Day 4 / Day 5 parameters: they matched a stratified rerun of Experiment C, so their values were sensible, but they did not match the CSV that was actually saved. The mismatch was a traceability problem, now removed.

### 4.3 New experiments
| Script | What | Why |
|---|---|---|
| `paper_faithful.py` | Raw data, default models, unstratified, seed 0; then 300 random splits | Re-create the paper's setup and show how likely its headline is |
| `repeated_cv.py` | 5-fold x 3 repeats on the same folds for all models; tuned models use **nested CV**; Nadeau-Bengio corrected paired t-tests | Leakage-free headline numbers, and a test of whether model differences are real |
| `experiment_e_recall.py` | Class weights and threshold tuning, repeated CV (5x5) | Improve recall, the clinically relevant weakness |

---

## 5. Results

### 5.1 Re-creating the paper (seed 0, raw data, default models, unstratified)
Test set: 62 diabetic of 192, matching what the paper's recall implies.

| Model | Ours | Paper | Diff | Our recall | Paper recall |
|---|---|---|---|---|---|
| Gradient Boosting | 80.73 | 81.25 | -0.52 | 61.29 | 62.90 |
| Logistic Regression | 80.21 | 80.73 | -0.52 | 58.06 | 58.06 |
| SVM | 77.08 | 80.21 | -3.13 | 46.77 | 59.68 |
| KNN | 75.52 | 78.13 | -2.61 | 58.06 | 51.61 |

GB and LR are close; SVM and KNN do not match, so we call this a partial reproduction. Other seeds (106, 280) also give exactly 81.25% for GB, so seed 0 is a strong lead rather than proof.

### 5.2 How lucky is 80%+? (300 random splits, same setup)
| Model | Mean | Std | Min | Max | Share of splits >= 80.2% |
|---|---|---|---|---|---|
| Gradient Boosting | 75.61 | 2.67 | 68.23 | 83.33 | 5.0% |
| Logistic Regression | 77.25 | 2.66 | 71.35 | 86.98 | 13.3% |
| SVM | 75.71 | 2.55 | 69.27 | 82.81 | 5.3% |
| KNN | 71.73 | 2.79 | 63.54 | 81.77 | 0.7% |

Figure: `Results/paper_split_spread.png`.

### 5.3 Our single-split results (stratified, seed 42, test accuracy %)
| Model | Baseline | B: preprocessing | C: tuned | D: feature selection |
|---|---|---|---|---|
| Gradient Boosting | 72.40 | 74.48 | 73.44 | 73.44 |
| Logistic Regression | 72.92 | 72.40 | 72.92 | 72.40 |
| SVM | 72.40 | 73.96 | 71.35 | 73.44 |
| KNN | 69.27 | 73.44 | 71.88 | 71.88 |

Observations: preprocessing (B) helps KNN by about 4 points (it needs scaling); tuning (C) and feature selection (D) do not help on the test set. Their cross-validation scores (77.8-78.5%) are higher than their test scores (71-73%) because the grids are large and the best CV score is optimistically selected. Experiment D's selectors kept 6-8 of 8 features, so no meaningful reduction was found. Gaps of 1-2 points are 2-4 patients out of 192.

Gap to the paper on this split (Day 4, tuned models): -7.8 (GB), -7.8 (LR), -8.9 (SVM), -6.3 (KNN) points. This gap is the difference between an average split and the paper's favourable split, not a fault in our models.

### 5.4 Variation over 10 stratified splits (Day 5, tuned parameters)
| Model | Accuracy (mean +/- std) | Recall (mean +/- std) |
|---|---|---|
| Gradient Boosting | 75.89 +/- 3.21 | 52.39 +/- 4.69 |
| KNN | 75.94 +/- 3.97 | 57.02 +/- 7.86 |
| Logistic Regression | 76.25 +/- 2.99 | 55.07 +/- 6.19 |
| SVM | 76.25 +/- 2.79 | 54.48 +/- 5.55 |

Caveat: parameters were tuned on the seed-42 training set, whose patients overlap with other seeds' test sets, so these are slightly optimistic. The nested CV below removes this.

### 5.5 Headline estimate: repeated 5-fold CV (3 repeats, 15 folds)
| Model | Paper-style (raw, default) | Preprocessed, default | Tuned (nested CV) |
|---|---|---|---|
| Gradient Boosting | 76.04 +/- 2.1 | 76.04 +/- 2.7 | 75.82 +/- 2.5 |
| Logistic Regression | 76.91 +/- 2.9 | 76.52 +/- 3.2 | 76.61 +/- 3.0 |
| SVM | 75.48 +/- 2.6 | 75.78 +/- 2.5 | 76.35 +/- 3.0 |
| KNN | 70.92 +/- 3.8 | 72.87 +/- 4.4 | 74.87 +/- 2.9 |
| Random Forest (extra) | - | 76.60 +/- 2.5 | - |

(+/- is the standard deviation across folds; the 95% interval for each mean is about +/-3 points, see `Results/repeated_cv_summary.csv`.)

Paired corrected t-tests (`Results/repeated_cv_paired_tests.csv`):
- GB vs LR vs SVM: no significant difference in any setup (p = 0.30-0.84). The paper's ranking of GB first is not supported. If anything, LR is nominally ahead.
- KNN is significantly worse than GB and LR only in the paper-style setup (p = 0.005-0.026) and vs LR when preprocessed (p = 0.04). After tuning it is not significantly different from the others (p = 0.20-0.59). Scaling plus tuning rescues KNN.
- Random Forest does no better than the others, which supports the view that about 76-77% is the ceiling.

### 5.6 Improving recall (5-fold x 5 repeats, mean over folds, %)
| Model | Setup | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | default | 76.90 | 72.31 | 55.45 | 62.51 |
| Logistic Regression | class_weight=balanced | 75.18 | 62.97 | 71.78 | 66.88 |
| Logistic Regression | tuned threshold | 72.16 | 57.53 | 79.84 | 66.63 |
| Gradient Boosting | default | 75.83 | 67.97 | 58.80 | 62.83 |
| Gradient Boosting | tuned threshold | 74.61 | 60.74 | 79.55 | 68.56 |
| SVM (linear) | default | 76.51 | 71.63 | 54.62 | 61.77 |
| SVM (linear) | class_weight=balanced | 75.54 | 63.66 | 71.41 | 67.14 |

The decision threshold is chosen from out-of-fold predictions on each fold's training part only (maximising F1), so no test information is used. Recall rises by 16-25 points and F1 by 4-6 points, at a cost of 1-4.7 points of accuracy. This is the one genuine improvement over the paper's models. These variants use fixed, reasonable hyperparameters rather than nested tuning.

---

## 6. Conclusions

- **Reproduction:** partly successful. With the paper's most plausible setup (seed 0) Gradient Boosting and Logistic Regression land within 0.5 points of the published 81.25% and 80.73%. SVM and KNN fall short by 2.6-3.1 points. The paper does not say enough to reproduce it exactly.
- **Why our default results are about 7 points lower:** our main split (seed 42, stratified, 69 diabetic test patients) is a typical split, whereas the paper's appears to be a favourable one. Averaged over splits both setups sit at 75-77%.
- **Paper's claims:** "Gradient boosting is best" is not statistically supported; all four models are within noise of each other once tuned. The accuracy figures should be read as 76% +/- 3, not 81%.
- **Improvement:** accuracy cannot be reliably improved beyond about 77% with this data and these models. Recall can be, by 16-25 points, using class weights or threshold tuning, which is the more useful metric for a screening tool.
- **Limitations:** Pima is small (768 rows) and a single population; the paper's exact split is inferred, not known; nested CV was run with 3 repeats for speed; Experiment E uses fixed hyperparameters; results are not clinical validation.

## 7. Files

- Code: `Code/` (start with `run_all.py`; shared settings in `common.py`).
- Results: `Results/` (`paper_faithful_*.csv`, `paper_split_spread.png`, `repeated_cv_*.csv/png`, `experiment_e_recall.csv`, plus the earlier day/experiment files, all regenerated).
- The Word report `Report/Diabetes_Paper_Reproduction_Final_Report.docx` is generated from this document and contains the same numbers.
