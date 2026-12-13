# 🌸 Iris Flower Classification Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-93.33%25-brightgreen)

## Project Overview

This project was developed as Task 1 of the Oasis Infobyte Data Science Internship (OIBSIP).

The objective is to build a multiclass machine learning classification system capable of predicting Iris flower species based on four physical measurements.

## Dataset

The Iris dataset is sourced directly from the scikit-learn library.

- Total observations: 150
- Input features: 4
- Target classes: 3
- Missing values: 0
- Class distribution: Balanced

### Input Features

| Feature | Description |
|---|---|
| Sepal Length | Length of the sepal in cm |
| Sepal Width | Width of the sepal in cm |
| Petal Length | Length of the petal in cm |
| Petal Width | Width of the petal in cm |

### Target Classes

- Iris Setosa
- Iris Versicolor
- Iris Virginica

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Joblib

## Project Methodology

1. Dataset loading and inspection
2. Exploratory data analysis
3. Data visualization
4. Correlation analysis
5. ANOVA F-test feature ranking
6. Stratified 80:20 train-test split
7. Feature scaling using StandardScaler
8. Machine learning model training
9. Model evaluation and comparison
10. Stratified 5-fold cross-validation
11. Best model selection
12. Prediction on sample flower measurements
13. Model serialization and verification

## Exploratory Data Analysis

### Pairwise Feature Relationships

![Iris Pairplot](images/iris_pairplot.png)

Petal measurements provide strong visual separation between species, particularly Setosa.

### Feature Distribution

![Iris Boxplots](images/iris_boxplots.png)

Petal length and petal width demonstrate clearer separation between species than sepal measurements.

### Correlation Analysis

![Correlation Heatmap](images/iris_correlation_heatmap.png)

Petal length and petal width exhibit a strong positive correlation.

## Feature Selection

ANOVA F-test was used to identify the most discriminative features.

| Feature | ANOVA F-Score | Rank |
|---|---:|---:|
| Petal Length | 1180.16 | 1 |
| Petal Width | 960.01 | 2 |
| Sepal Length | 119.26 | 3 |
| Sepal Width | 49.16 | 4 |

![Feature Ranking](images/iris_feature_selection.png)

All four features were retained for model training.

## Machine Learning Models

Three classification algorithms were implemented:

- Logistic Regression
- K-Nearest Neighbors
- Random Forest Classifier

StandardScaler was integrated into the Logistic Regression and KNN pipelines to prevent preprocessing-related data leakage.

## Model Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 93.3% | 93.3% | 93.3% | 93.3% |
| K-Nearest Neighbors | 93.3% | 94.4% | 93.3% | 93.3% |
| Random Forest | 90.0% | 90.2% | 90.0% | 90.0% |

![Model Comparison](images/iris_model_comparison.png)

### Confusion Matrices

![Confusion Matrices](images/iris_confusion_matrices.png)

### Cross-Validation

![Cross-Validation](images/iris_cross_validation.png)

## Best Performing Model

**Logistic Regression**

| Metric | Score |
|---|---:|
| Mean 5-Fold Cross-Validation Accuracy | 95.83% |
| Test Accuracy | 93.33% |
| Macro Precision | 93.33% |
| Macro Recall | 93.33% |
| Macro F1-Score | 93.33% |
| Correct Test Predictions | 28/30 |

Logistic Regression was selected based on its cross-validation ranking, computational efficiency and interpretability.

## Sample Prediction

| Measurement | Value |
|---|---:|
| Sepal Length | 5.1 cm |
| Sepal Width | 3.5 cm |
| Petal Length | 1.4 cm |
| Petal Width | 0.2 cm |

**Predicted Species: Iris Setosa**

## Model Serialization

The trained Logistic Regression pipeline was saved using Joblib.

Model location:

`models/iris_classifier.joblib`

The saved model was successfully reloaded and verified against the original model prediction.

## Project Structure

```text
Task1_Iris_Classification/
├── SaniaAnjum_Task1.ipynb
├── README.md
├── requirements.txt
├── images/
│   ├── iris_pairplot.png
│   ├── iris_boxplots.png
│   ├── iris_correlation_heatmap.png
│   ├── iris_feature_selection.png
│   ├── iris_confusion_matrices.png
│   ├── iris_model_comparison.png
│   └── iris_cross_validation.png
└── models/
    └── iris_classifier.joblib
```

## Installation and Execution

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the notebook:

```bash
jupyter notebook SaniaAnjum_Task1.ipynb
```

## Limitations

- The dataset contains only 150 observations.
- Test performance is based on 30 observations.
- Holdout results were inspected before final cross-validation-based model selection.
- Additional independent data would be required to establish real-world generalization.

## Future Enhancements

- Hyperparameter optimization
- Interactive Streamlit application
- FastAPI prediction endpoint
- Additional independent validation

## Conclusion

This project demonstrates an end-to-end machine learning classification workflow, including exploratory data analysis, feature analysis, preprocessing, model training, evaluation, cross-validation and model serialization.

Logistic Regression achieved a mean cross-validation accuracy of 95.83% and a test accuracy of 93.33%.

## Author

**Sania Anjum**

Data Science Intern | Oasis Infobyte

## Acknowledgement

Oasis Infobyte — Data Science Internship Program

#OIBSIP #DataScience #MachineLearning #Python
