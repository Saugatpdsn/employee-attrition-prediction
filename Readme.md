
# Employee Attrition Prediction

An educational Data Science and Machine Learning project combining **SQL, Python, Machine Learning, and Streamlit** to analyze employee attrition patterns and demonstrate attrition classification.

## Project Overview

Employee attrition refers to employees leaving an organization. This project explores factors associated with employee attrition and builds a machine learning model to predict whether an employee belongs to the `Yes` or `No` attrition class.

### Project Workflow

1. Data collection and understanding
2. Data cleaning and preprocessing
3. MySQL database creation
4. SQL queries and data analysis
5. Python and SQL integration
6. Exploratory Data Analysis (EDA)
7. Statistical hypothesis testing
8. Feature engineering and preprocessing
9. Machine Learning model training
10. Model evaluation and comparison
11. Hyperparameter tuning
12. Classification threshold tuning
13. Model saving and prediction
14. Streamlit dashboard development

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- MySQL / MariaDB
- SQLAlchemy
- PyMySQL
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Dataset Information

**Dataset:** IBM HR Analytics Employee Attrition & Performance

**Original dataset dimensions:**
- Rows: 1,470
- Columns: 35
- Missing values: 0
- Duplicate records: 0

### Target Distribution

| Attrition | Employees | Percentage |
|---|---:|---:|
| No | 1,233 | 83.88% |
| Yes | 237 | 16.12% |
| Total | 1,470 | 100% |

The dataset contains an imbalanced target variable. Therefore, accuracy alone is not sufficient for evaluating model performance.

## Project Structure

```text
employee-attrition-prediction/
│
├── app.py
│
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│
├── models/
│   ├── employee_attrition_model.pkl
│   └── classification_threshold.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_mysql_integration.ipynb
│   └── 03_python_sql_integration.ipynb
│
├── sql/
│   ├── create_database.sql
│   └── analysis_queries.sql
│
├── visualizations/
│
└── README.md
```

## Database Design

Created a MySQL database named:

`employee_attrition_db`

The dataset was divided into four relational tables:

| Table | Description |
|---|---|
| employees | Employee personal and education information |
| job_details | Job roles, salary and employment history |
| work_environment | Overtime and satisfaction information |
| attrition_status | Employee attrition status |

Each table contains 1,470 records.

Python was connected to MySQL using SQLAlchemy and PyMySQL. SQL JOIN operations were used to combine the four tables into a single dataset for machine learning.

## SQL Analysis

The following SQL concepts were applied:

- CREATE DATABASE and CREATE TABLE
- Primary keys and foreign keys
- INSERT and SELECT
- WHERE and ORDER BY
- GROUP BY and HAVING
- Aggregate functions
- INNER JOIN
- Subqueries
- Common Table Expressions (CTEs)
- Window functions
- RANK, DENSE_RANK and ROW_NUMBER

### Some SQL Findings

**Overall attrition rate:** 16.12%

**Overtime analysis:**

| Overtime | Attrition Rate |
|---|---:|
| Yes | 30.53% |
| No | 10.44% |

**Department analysis:**

| Department | Attrition Rate |
|---|---:|
| Sales | 20.63% |
| Human Resources | 19.05% |
| Research & Development | 13.84% |

These findings show associations in the dataset, not proof of causation.

## Exploratory Data Analysis

EDA was performed to understand employee characteristics and identify patterns.

Major areas explored:

- Age distribution
- Monthly income distribution
- Attrition by department
- Attrition by job role
- Overtime and attrition
- Job satisfaction
- Work-life balance
- Employee tenure
- Correlation analysis
- Outlier analysis

### Statistical Analysis

The following statistical tests were performed:

- Chi-square test
- Welch's independent two-sample t-test
- Cramér's V

These tests helped examine relationships between categorical variables and differences in numerical group means.

## Machine Learning

### Feature Preparation

The target variable was encoded as:

- Yes = 1
- No = 0

Excluded features:

- EmployeeNumber: Identifier
- Gender: Sensitive personal attribute
- MaritalStatus: Sensitive personal attribute

Total input features: **21**

### Preprocessing

- StandardScaler for numerical features
- OneHotEncoder for categorical features
- Stratified train-test split
- 80% training data
- 20% testing data

### Models Implemented

1. Logistic Regression
2. Balanced Logistic Regression
3. Random Forest
4. Gradient Boosting

### Model Evaluation

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Classification Report

## Cross-Validation

Stratified 5-Fold Cross-Validation was used to compare Logistic Regression models.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.878 | 0.744 | 0.395 | 0.510 | 0.830 |
| Balanced Logistic Regression | 0.751 | 0.365 | 0.716 | 0.481 | 0.821 |

## Hyperparameter Tuning

GridSearchCV was used to tune Logistic Regression.

Parameters tested:

- C: 0.01, 0.1, 1, 10, 100
- class_weight: None, balanced

Best parameters:

```python
{
    "classifier__C": 10,
    "classifier__class_weight": None
}
```

Best cross-validation F1-score: **0.5233**

## Classification Threshold Tuning

Different classification thresholds were evaluated.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.30 | 0.542 | 0.684 | 0.605 |
| 0.40 | 0.606 | 0.526 | 0.563 |
| 0.50 | 0.720 | 0.474 | 0.571 |
| 0.60 | 0.789 | 0.395 | 0.526 |

Threshold 0.30 was selected because it produced the highest validation F1-score among the tested thresholds.

## Final Model Performance

The tuned Logistic Regression model was evaluated using the selected 0.30 threshold.

| Metric | Score |
|---|---:|
| Accuracy | 82.99% |
| Precision | 46.94% |
| Recall | 48.94% |
| F1-score | 47.92% |
| ROC-AUC | 76.90% |

### Confusion Matrix

```text
[[221  26]
 [ 24  23]]
```

The model correctly identified 23 of the 47 actual attrition cases in the test set.

**Note:** The test set was used during earlier model comparisons. These results should not be considered an independent, untouched final evaluation.

## Model Saving

The trained model was saved using Joblib.

```python
import joblib

joblib.dump(
    final_model,
    "models/employee_attrition_model.pkl"
)

joblib.dump(
    0.30,
    "models/classification_threshold.pkl"
)
```

The saved pipeline includes preprocessing and the trained Logistic Regression model.

## Streamlit Application

An interactive Streamlit dashboard was developed to demonstrate model predictions.

Application features:

- Employee information input form
- Personal information section
- Job information section
- Work environment and satisfaction section
- Attrition probability score
- Classification result
- Employee input summary
- Model information

### Run the Application

Install the required libraries:

```bash
pip install pandas numpy scikit-learn sqlalchemy pymysql matplotlib seaborn joblib streamlit
```

Run the Streamlit application:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Key Learning Outcomes

- Integrating SQL with Python for data science
- Designing relational databases
- Performing SQL-based data analysis
- Conducting exploratory data analysis
- Applying statistical hypothesis testing
- Handling imbalanced datasets
- Comparing machine learning algorithms
- Performing cross-validation
- Tuning hyperparameters
- Understanding classification thresholds
- Saving and loading trained machine learning pipelines
- Developing an interactive Streamlit application

## Future Improvements

- Improve model performance and recall.
- Perform more comprehensive error analysis.
- Add logically consistent input validation.
- Add model explainability using SHAP.
- Add additional visualizations to the dashboard.
- Improve probability calibration and evaluate threshold stability.
- Deploy the application online.

## Disclaimer

This is an educational data science project using the IBM HR Analytics Employee Attrition dataset. It is not a validated employment assessment tool. Predictions must not be used to make hiring, firing, promotion, retention or other employment decisions.
