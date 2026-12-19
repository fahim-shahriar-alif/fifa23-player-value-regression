# FIFA 23 Player Market Value Prediction

Multivariate linear regression trained with **mini-batch gradient descent**, written from scratch in NumPy, with **simulated annealing** (compared against hill climbing) for feature selection.

CSE 425 (Artificial Intelligence) project, Independent University, Bangladesh.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fahim-shahriar-alif/fifa23-player-value-regression/blob/main/notebook/FIFA23_Player_Value_Regression.ipynb)

## Problem

Predict a football player's market value (`value_eur`) from their profile and in-game attributes: age, potential, pace, passing, skills, position, work rate and so on.

- **Target:** the model predicts `log(1 + value_eur)`, because raw value is very right-skewed. The skewness is 7.71 before the transform and 0.66 after it.

## Dataset

FIFA 23 Complete Player Dataset on Kaggle: <https://www.kaggle.com/datasets/stefanoleone992/fifa-23-complete-player-dataset> (file `male_players (legacy).csv`).

- The data file is not included in this repository because of its size (over 100 MB).
- After keeping FIFA 23 only and removing goalkeepers and players with missing values, 16,396 outfield players remain.
- The data is split 80/20 into 13,116 training players and 3,280 test players.

## Method

1. **Preprocessing:**
   - Numeric features: median imputation, then standardization.
   - Categorical features: one-hot encoding with `drop="first"`.
   - All preprocessing is fit on the training set only.
2. **Linear regression with mini-batch gradient descent:**
   - Implemented from scratch: batch size 64, α = 0.03, 100 epochs.
   - Checked against the normal equation (J\* = 0.06359; GD reaches 0.06380).
3. **Comparison of gradient descent types:** batch vs stochastic vs mini-batch.
4. **Multicollinearity check:** VIF and condition number, using all 46 candidate features.
5. **Feature selection by local search:**
   - Search space: a 46-bit mask, which gives 2⁴⁶ possible subsets.
   - Objective: 5-fold CV-RMSE + λ·k, with λ = 0.001.
   - Simulated annealing settings: T₀ = 0.02, cooling 0.995, 1,500 iterations.
   - Compared with hill climbing from 5 random starts.
6. **Evaluation:** test metrics, 5-fold cross-validation, residual diagnostics, error by value band, and interpretation of the coefficients.

## Results (test set)

| Model | Features | R² (log) | R² (EUR) | Median abs. % error |
|---|---|---|---|---|
| Mean baseline | 0 | 0.000 | -0.055 | 64.0 |
| Raw EUR target | 46 | n/a | 0.548 | 117.2 |
| Log target, all features | 46 | 0.909 | 0.811 | 20.8 |
| Log target, hill climbing subset | 15 | 0.906 | 0.815 | 21.2 |
| **Log target, simulated annealing subset (final)** | **14** | **0.905** | **0.814** | **21.0** |

**Feature selection:**
- Simulated annealing reduced the features from 46 to 14 with almost no loss in accuracy.
- Multicollinearity dropped sharply: the condition number went from 63,255 to 46, and the maximum VIF went from 3,104 to 5.8.

**Stability:** 5-fold cross-validation R² is 0.908 ± 0.001.

**Main limitation:** the most valuable players are underpredicted by about 14%. Their price includes fame and marketing effects that are not in the data.

## Repository structure

```
notebook/   Colab notebook (22 code blocks, with outputs)
report/     IEEE-format project report (PDF) and its LaTeX source
results/    Output figures and results_summary.csv
evidence/   Evidence of execution on Google Colab (PDF and screenshots)
```

## How to run

1. Open the notebook in Google Colab using the badge above.
2. Download the dataset from Kaggle and put `male_players (legacy).csv.zip` in your Google Drive at `MyDrive/Project AI/`. Alternatively, change `DATA_PATH` in Block 2.
3. Run the blocks in order.

Requirements: Python 3, NumPy, pandas, matplotlib, seaborn, SciPy and scikit-learn (scikit-learn is used only for the split and preprocessing).

## Author

Fahim Shahriar Alif (2221079), CSE 425 Section 2. Course instructor: Dr. Rashedur Rahman.
