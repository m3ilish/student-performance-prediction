# Predicting Student Pass/Fail from Demographics

Can a student's background alone predict whether they pass their exams? This project trains and compares four machine learning models that predict pass/fail **using only demographic features — no test scores as input**.

Machine Learning course project (CE377) at the German Jordanian University (GJU), built in a team of two.

## Result in one line

**Logistic Regression reached 70.0% accuracy (F1 0.784, ROC-AUC 0.710)** — 9.7 points above the 60.3% baseline, and it beat Random Forest, Gradient Boosting and XGBoost while training 6–11× faster.

## Dataset

The public [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) dataset: 1,000 students, 8 columns, no missing values. Download `StudentsPerformance.csv` from Kaggle and place it in the project folder.

## Approach

1. **Clean and label** (`clean_data.py`)
   - Adds `total_score` and a pass/fail target: **Pass only if all three subjects are ≥ 60**
   - Adds a 5-level `performance_level` (Excellent → Fail)
2. **Explore** (`visualizations.py`) — score distributions, gender × test preparation, parental education
3. **Check correlations** (`correlation_analysis.py`) — how each demographic feature relates to the total score
4. **Train and compare models** (`train_models.py`)
   - Features: lunch type, test preparation, parental education (ordinal), gender
   - Race/ethnicity was deliberately **left out**: little unique signal and a real ethical risk
   - Stratified 80/20 split, four models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost

## Results

| Model | Accuracy | F1 | ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **70.0%** | **0.784** | **0.710** |
| Baseline (always predict the majority class) | 60.3% | – | – |

**What drives the prediction** (Logistic Regression, normalised coefficients):

| Feature | Importance |
|---|---|
| Lunch type (free/reduced vs standard) | 50.3% |
| Test preparation course | 37.1% |
| Parental education | 9.9% |
| Gender | 2.8% |

![Scores by gender and test preparation](docs/gender_testprep_comparison.png)

![Scores by parental education](docs/parental_education_impact.png)

## Key findings

- **Socioeconomic status matters most.** Lunch type (a proxy for family income) is the strongest predictor.
- **Test preparation is the most actionable factor.** Completing the course adds 6–8 points in every subject.
- **Simple won.** The linear model beat the ensembles, so the relationship is close to linear and a more complex model adds nothing here.
- **Limits:** 70% accuracy also means demographics alone leave a lot unexplained, which is reassuring rather than a flaw. The dataset is small and widely used for teaching, so results should not be generalised to real schools.

## How to run

```bash
pip install -r requirements.txt

python clean_data.py            # creates StudentsPerformance_Essential.csv
python visualizations.py        # saves the charts
python correlation_analysis.py  # prints feature correlations
python train_models.py          # trains and compares the four models
```

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · Matplotlib · seaborn
