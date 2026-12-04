# Student Performance – Project 1 (Level 4)

Complete mini-project applying the five course sections (cleaning, EDA, feature engineering & encoding, linear regression, neural network + confusion matrix) to the **Student Performance (Math)** dataset.

## Dataset
`mat2.csv` – 395 students from two Portuguese secondary schools, 33 columns (demographics, family, school and social features, plus grades `G1`, `G2`, `G3` on a 0–20 scale).
Source: Cortez, P. & Silva, A. (2008), *Using Data Mining to Predict Secondary School Student Performance*; also available on Kaggle (`henryshan/student-performance-prediction`).

## Files
| File | Purpose |
|---|---|
| `project1_student_performance.ipynb` | Notebook with all five sections (run in Jupyter or Google Colab) |
| `project1_student_performance.py` | Same code as one runnable script |
| `mat2.csv` | Raw data (upload it next to the notebook) |
| `outputs/` | Cleaned, feature-engineered and encoded CSV files |
| `figures/` | Charts and confusion matrices |
| `run_log.txt` | Console output of one full run |

## How to run
```
pip install -r requirements.txt
python project1_student_performance.py
```

## Main results
- Data was already clean: 0 missing values and 0 duplicate rows (after removing the saved index column `Unnamed: 0`).
- Feature engineering: `Grade_Trend`, `Avg_Grade_G1G2`, `Log_Absences` (skew 3.67 → 0.07), `Age_Group`; one-hot encoding gives 395 rows × 66 columns.
- Linear regression (age → G3): MAE 3.54 vs 3.65 baseline, so age alone is a weak predictor. Using G2: MAE 1.21.
- Neural network, Pass (G3 ≥ 10) vs Fail: Model A (age + studytime) 69.6% accuracy but only 12% recall on failing students; Model B (+ G1, G2) 88.6% accuracy and 92% recall on failing students.

## Notes
- The pass threshold of 10 is a teaching choice. Results come from one 80/20 split of a small dataset.
