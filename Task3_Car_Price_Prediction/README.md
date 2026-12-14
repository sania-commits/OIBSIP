# 🚗 Car Price Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3-blue)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-Regression-yellow)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)

## 📌 Project Overview

An end-to-end machine learning project developed as part of the
Oasis Infobyte Data Science Internship (OIBSIP).

The project predicts historical used-car selling prices using
vehicle specifications, manufacturer information, ownership
history, fuel efficiency and vehicle usage.

**Author:** Sania Anjum  
**Internship:** Oasis Infobyte  
**Domain:** Data Science  
**Task:** 3 - Car Price Prediction  

---

## 🏆 Project Highlights

| Metric | Result |
|---|---:|
| Cleaned Dataset Records | 6,907 |
| Input Features | 15 |
| Regression Models Compared | 6 |
| Cross-Validation Folds | 5 |
| Final Model | Gradient Boosting (Tuned) |
| Test R² | 0.9245 |
| Test MAE | ₹73,577.57 |
| Test RMSE | ₹129,243.77 |
| Test MAPE | 17.78% |
| RMSE Reduction Over Baseline | 73.21% |
| Serialized Model Size | 189.50 KB |

---

## 🎯 Project Objectives

- Analyze historical used-car selling prices.
- Identify influential vehicle price predictors.
- Perform data cleaning and feature engineering.
- Compare multiple machine learning algorithms.
- Optimize regression model hyperparameters.
- Evaluate model generalization.
- Develop reusable prediction functionality.
- Serialize and verify the trained model.

---

## 📊 Dataset

**Dataset:** Vehicle Dataset from CarDekho

**Source:** [Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)

**Target Variable:** selling_price (INR)

| Dataset Component | Records |
|---|---:|
| Cleaned Dataset | 6,907 |
| Training Dataset | 5,525 |
| Testing Dataset | 1,382 |
| Input Features | 15 |

The dataset contains vehicle information including manufacturing
year, brand, fuel type, transmission, engine capacity, maximum
power, mileage and ownership history.

---

## 🛠️ Technology Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook
- Git and GitHub

---

## 🔄 Machine Learning Architecture

```mermaid
flowchart TD
    A[Raw CarDekho Dataset] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Exploratory Data Analysis]
    D --> E[Train-Test Split]
    E --> F[Preprocessing Pipeline]
    F --> G[Regression Model Comparison]
    G --> H[Cross-Validation]
    H --> I[Log Target Experiments]
    I --> J[Hyperparameter Optimization]
    J --> K[Final Model Selection]
    K --> L[Test Evaluation]
    L --> M[Feature Importance]
    M --> N[Model Serialization]
    N --> O[Reusable Price Prediction]
```

---

## 🧹 Data Cleaning and Preprocessing

- Removed duplicate records.
- Standardized categorical values.
- Extracted numerical engine specifications.
- Handled invalid numerical values.
- Separated mileage measurement units.
- Applied missing value imputation.
- Implemented numerical feature scaling.
- Applied one-hot encoding to categorical features.
- Used a training-only preprocessing pipeline.

---

## ⚙️ Feature Engineering

| Feature | Description |
|---|---|
| Car_Age | Vehicle age using a 2020 reference year |
| Brand | Manufacturer extracted from vehicle name |
| KM_Per_Year | Estimated annual kilometres driven |
| Power_to_Engine_Ratio | Engine power relative to capacity |
| Mileage_KMPL | Mileage measured in km/litre |
| Mileage_KMPKG | Mileage measured in km/kg |

---

## 📈 Exploratory Data Analysis

### Selling Price Distribution

![Price Distribution](images/car_price_distribution.png)

### Vehicle Age vs Selling Price

![Vehicle Age](images/car_age_vs_price.png)

### Selling Price by Fuel Type

![Fuel Type](images/car_price_by_fuel.png)

### Top Brands by Median Selling Price

![Brand Analysis](images/car_top_brands_by_price.png)

### Engine Power vs Selling Price

![Engine Power](images/car_engine_power_vs_price.png)

### Correlation Heatmap

![Correlation Heatmap](images/car_correlation_heatmap.png)

---

## 🤖 Machine Learning Model Comparison

Six regression algorithms were evaluated using five-fold
cross-validation.

| Model | CV RMSE | CV R² |
|---|---:|---:|
| Gradient Boosting | ₹157,684.29 | 0.9103 |
| XGBoost | ₹167,818.45 | 0.8981 |
| Random Forest | ₹174,982.04 | 0.8898 |
| Ridge Regression | ₹274,473.71 | 0.7283 |
| Linear Regression | ₹277,007.92 | 0.7212 |
| Dummy Regressor | ₹541,157.46 | -0.0518 |

### Model Comparison

![Model Comparison](images/model_comparison_rmse.png)

### Overfitting Analysis

![Overfitting Analysis](images/model_overfitting_analysis.png)

### Log-Transformed Target Experiment

![Target Transformation](images/model_log_target_comparison.png)

---

## ⚡ Hyperparameter Optimization

RandomizedSearchCV was used to optimize the selected regression
algorithm using five-fold cross-validation.

| Metric | Before Tuning | After Tuning |
|---|---:|---:|
| CV RMSE | ₹157,684.29 | ₹155,188.78 |
| CV R² | 0.9103 | 0.9123 |

The tuned Gradient Boosting model achieved approximately
1.58% improvement in cross-validation RMSE.

---

## 🏆 Final Model Evaluation

**Selected Model:** Gradient Boosting (Tuned)

| Metric | Training | Testing |
|---|---:|---:|
| MAE | ₹58,171.96 | ₹73,577.57 |
| RMSE | ₹82,599.90 | ₹129,243.77 |
| R² | 0.9759 | 0.9245 |
| MAPE | 15.14% | 17.78% |

### Baseline Comparison

| Model | Test RMSE |
|---|---:|
| Dummy Regressor | ₹482,358.83 |
| Tuned Gradient Boosting | ₹129,243.77 |

The final model reduced test RMSE by approximately 73.21%
compared to the baseline.

### Actual vs Predicted Prices

![Actual vs Predicted](images/final_actual_vs_predicted.png)

### Residual Distribution

![Residual Distribution](images/final_residual_distribution.png)

### Residual Analysis

![Residual Analysis](images/final_residual_scatterplot.png)

### Prediction Error by Price Segment

![Price Segment](images/final_error_by_price_segment.png)

---

## 🔍 Explainable AI and Feature Importance

Permutation importance was used to identify the most influential
input features.

| Rank | Feature | Mean Increase in RMSE |
|---:|---|---:|
| 1 | Max_Power_BHP | ₹266,232.31 |
| 2 | Car_Age | ₹214,862.81 |
| 3 | Brand | ₹44,256.32 |
| 4 | km_driven | ₹38,742.75 |
| 5 | Engine_CC | ₹21,875.61 |

![Feature Importance](images/final_permutation_feature_importance.png)

Feature importance represents predictive reliance and does
not establish causal relationships.

---

## 💡 Business Insights

- Engine power is the most influential predictor in the model.
- Vehicle age provides important information about depreciation.
- Manufacturer information contributes to resale price estimation.
- Kilometres driven provide information about vehicle usage.
- Engine capacity contributes to vehicle price prediction.

Potential applications include historical price estimation,
automotive analytics and dealership decision-support systems.

---

## 🚘 Sample Car Price Predictions

The project includes reusable prediction functionality for
illustrative vehicle specifications.

![Sample Predictions](images/final_sample_car_predictions.png)

The prediction function automatically generates engineered
features and passes them to the saved machine learning pipeline.

---

## 📦 Model Serialization

The complete trained pipeline is saved using Joblib.

| File | Description |
|---|---|
| car_price_predictor.joblib | Trained preprocessing and regression pipeline |
| model_metadata.json | Input schema, metrics and library versions |

The serialized model was reloaded and verified.

**Maximum prediction difference:** 0.0

---

## 📂 Project Structure

```text
Task3_Car_Price_Prediction/
│
├── SaniaAnjum_Task3.ipynb
├── README.md
├── requirements.txt
│
├── data/
│   ├── car_details.csv
│   └── car_details_processed.csv
│
├── images/
│   └── EDA and model evaluation visualizations
│
├── models/
│   ├── car_price_predictor.joblib
│   └── model_metadata.json
│
└── results/
    ├── all_model_comparison.csv
    ├── best_hyperparameters.json
    ├── feature_importance.csv
    ├── final_model_metrics.csv
    ├── final_model_summary.json
    ├── hyperparameter_tuning_comparison.csv
    ├── largest_prediction_errors.csv
    ├── model_cross_validation_results.csv
    ├── price_segment_analysis.csv
    ├── randomized_search_results.csv
    ├── sample_predictions.csv
    └── test_predictions.csv
```
**Note:** Dataset CSV files and individual prediction reports
are excluded from the public repository pending dataset
redistribution permission. These files can be generated
locally by executing the notebook.
---

## 🚀 Installation and Execution

### Clone the repository

```bash
git clone https://github.com/sania-commits/OIBSIP.git

cd OIBSIP/Task3_Car_Price_Prediction
```

### Create a virtual environment

```bash
python -m venv .venv

source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Download the dataset

Download "Car details v3.csv" from the Kaggle dataset source.

Create a data directory and save the file as:

data/car_details.csv

### Launch Jupyter Notebook

```bash
jupyter notebook
```

Open SaniaAnjum_Task3.ipynb and execute the notebook.

---

## 🔧 Load the Saved Model

```python
import joblib

model = joblib.load(
    "models/car_price_predictor.joblib"
)
```

The model expects the 15 engineered input features documented
in model_metadata.json.

The notebook includes the reusable input preparation and
prediction functions.

Only load serialized models from trusted sources.

---

## ⚠️ Limitations

- The dataset represents historical vehicle prices.
- Vehicle age uses a fixed 2020 reference year.
- Current market conditions are not included.
- Vehicle condition and accident history are unavailable.
- Geographic price variations are not considered.
- Correlated features may affect permutation importance.
- Identical predictor combinations may occur across the
  random training and testing partitions.
- Model selection may introduce optimism into CV scores.
- The model is not a current market valuation service.

---

## 🔮 Future Enhancements

- SHAP-based explainability.
- FastAPI REST API.
- Streamlit prediction application.
- Group-based validation.
- Prediction uncertainty estimation.
- Current automotive market data integration.
- Cloud deployment.
- Model monitoring.

---

## 👩‍💻 Author

**Sania Anjum**

Data Scientist | Machine Learning | Artificial Intelligence

[GitHub Profile](https://github.com/sania-commits)

---

## 🙏 Acknowledgement

Thanks to Oasis Infobyte for providing the opportunity to
develop practical machine learning skills through the
Data Science Internship.

#OIBSIP #DataScience #MachineLearning #Python
