# Vehicle Sale Price Prediction

A machine learning system for predicting the auction sale price of second-hand vehicles using the Datium dataset. The project covers exploratory data analysis, feature engineering, model training and comparison, and a Streamlit web application for interactive predictions.

## Table of Contents

- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Data Pipeline](#data-pipeline)
- [Feature Engineering](#feature-engineering)
- [Models and Results](#models-and-results)
- [Web Application](#web-application)
- [Configuration](#configuration)
- [Outputs](#outputs)

## Problem Statement

Given a set of vehicle attributes such as make, body style, year of manufacture, odometer reading, sale category, and various mechanical specifications, predict the final auction sale price (Sold_Amount). The model must not use any valuation columns (AvgWholesale, AvgRetail, GoodWholesale, GoodRetail, TradeMin, TradeMax, PrivateMax) as input features, since these would constitute data leakage.

## Dataset

The data comes from Datium, an Australian vehicle market data provider. It is provided in tab-separated .rpt files.

- Training set: DatiumTrain.rpt with 50,704 rows and 130 columns
- Test set: DatiumTest.rpt with 11,488 rows and 130 columns
- Target column: Sold_Amount
- Sale dates range from July 1999 to January 2016
- 26 columns have more than 95 percent missing values (mostly electric vehicle and alternative engine fields)
- 18 columns have between 40 and 95 percent missing values
- Zero duplicate rows in both train and test sets
- Only 4 rows in the training set have a missing target value

## Project Structure

```
Vehicle Sale Price Prediction/
    app.py                          Streamlit web application
    DatiumTrain.rpt                 Training data (tab-separated)
    DatiumTest.rpt                  Test data (tab-separated)
    requirements.txt                Python dependencies
    README.md                       This file
    src/
        run_eda.py                  Script to run exploratory data analysis
        train_models.py             Script to train and compare models
        datium_price_prediction/
            __init__.py             Package marker
            config.py               Paths, constants, forbidden features
            data.py                 Data loading and temporal split logic
            features.py             Feature engineering and preprocessing
            trainer.py              Model training, comparison, and persistence
            tracker.py              Local experiment tracker (JSONL and CSV)
    outputs/
        eda/                        EDA charts and data quality summary
        models/                     Trained model artifacts and diagnostics
        predictions/                Test set predictions
    logs/
        experiments.csv             Flat experiment log
        experiments.jsonl           Structured experiment log
```

## Installation

Requires Python 3.10 or later.

```
git clone <repository-url>
cd "Vehicle Sale Price Prediction"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies listed in requirements.txt:

- numpy (>= 1.26)
- pandas (>= 2.2)
- scikit-learn (1.5.2)
- matplotlib (>= 3.9)
- seaborn (>= 0.13)
- joblib (>= 1.4)
- streamlit (>= 1.36)

## Usage

### Run Exploratory Data Analysis

```
python src/run_eda.py
```

This produces presentation-quality charts and a JSON data quality summary under outputs/eda/. Generated plots include:

- EDA dashboard (target distribution, log-transformed distribution, KM vs price, median price by year group)
- Missingness profile (top 22 columns by missing percentage)
- Segment landscape (price by top makes, median price heatmap by body style and sale category)
- Train-test distribution shift comparison (SaleCategory, FuelTypeDescription, DriveCode)
- Correlation matrix (top numeric features correlated with Sold_Amount)

### Train Models

```
python src/train_models.py
```

This trains multiple model candidates, evaluates them on a temporal holdout validation split, selects the best model by MAE, retrains it on the full training data, scores the test set, and saves all artifacts under outputs/models/ and outputs/predictions/.

### Launch the Web Application

```
streamlit run app.py
```

This starts an interactive browser application where users can input vehicle specifications and receive a predicted sale price.

## Data Pipeline

### Loading

Data is loaded from .rpt files using tab-separated parsing with BOM-safe UTF-8 encoding.

### Splitting

A temporal holdout split is used for validation. Rows are sorted by Sold_Date and the first 80 percent by date order becomes the training fold, while the remaining 20 percent becomes the validation fold. This simulates real-world conditions where the model must predict future sales from historical data. If the date column cannot be parsed, the split falls back to row-order partitioning.

### Feature Exclusion

The following columns are explicitly removed to prevent data leakage:

- AvgWholesale, AvgRetail, GoodWholesale, GoodRetail, TradeMin, TradeMax, PrivateMax (valuation columns forbidden by project rules)
- VIN, EngineNum (identifier columns that cause overfitting)

## Feature Engineering

The FeatureBuilder class learns all preprocessing decisions from the training split only and applies them consistently to validation and test data. This prevents information leakage from future data.

Steps performed:

1. Date parsing: Sold_Date is parsed to extract Sold_Year, Sold_Month, and Sold_Quarter. Compliance_Date is parsed to extract Comp_Year and Comp_Month.
2. Age features: Vehicle_Age_Years is derived from Age_Comp_Months. Age_From_YearGroup is calculated as the difference between Sold_Year and YearGroup.
3. Mileage features: KM_Per_Year is computed as odometer divided by age in years. Log_KM is the log-transformed odometer reading.
4. Numeric coercion: Object columns that are effectively numeric (at least 98.5 percent parseable and at least 15 unique values) are coerced to numeric type.
5. Column removal: Columns with more than 97 percent missing values, constant columns, and high-cardinality columns (more than 300 unique values) are dropped.
6. Rare category mapping: Categories with fewer than 60 occurrences are replaced with a single **RARE** token.
7. Numeric clipping: Extreme outliers are clipped at the 0.1st and 99.9th percentiles using bounds learned from training data.

After feature engineering, 94 features are retained for model input.

## Models and Results

Four model candidates are trained and compared on the temporal validation split:

| Model                        | MAE  | RMSE  | R2     | MAPE (%) | Training Time (s) |
| ---------------------------- | ---- | ----- | ------ | -------- | ----------------- |
| HistGradientBoosting_Ordinal | 1911 | 3093  | 0.909  | 13.94    | 4.5               |
| RandomForest_Ordinal         | 2058 | 3067  | 0.910  | 17.17    | 24.5              |
| Dummy_Median_Baseline        | 6856 | 10370 | -0.027 | 70.07    | 0.4               |
| Ridge_OneHot_LogTarget       | 7953 | 12464 | -0.484 | 48.93    | 1.7               |

### Selected Model

HistGradientBoosting_Ordinal was selected as the best model based on lowest MAE. Key configuration:

- Learning rate: 0.05
- Maximum iterations: 500
- Maximum leaf nodes: 63
- L2 regularization: 1.0
- Early stopping: enabled
- Encoding: ordinal encoding for categorical features

### Test Set Performance

After retraining on the full training set (50,700 rows), the selected model achieved on the provided test set (11,488 rows):

- MAE: 1949
- RMSE: 3387
- R2: 0.912
- MAPE: 14.02%

### Model Descriptions

- Dummy_Median_Baseline: Always predicts the median training target. Serves as a sanity check baseline.
- Ridge_OneHot_LogTarget: Ridge regression with one-hot encoded categoricals, standard-scaled numerics, and log-transformed target. Provides a linear reference point.
- RandomForest_Ordinal: Random forest with 250 trees, max depth 28, ordinal-encoded categoricals. A strong ensemble baseline.
- HistGradientBoosting_Ordinal: Histogram-based gradient boosting with ordinal encoding. Natively handles missing values and is fast on medium-sized datasets.

### Diagnostics

Residual plots (residuals vs predicted, actual vs predicted) and segment-level diagnostics are generated for both the validation and test splits. Segment diagnostics break down MAE by SaleCategory, BodyStyleDescription, and Branch for segments with at least 40 samples.

## Web Application

The Streamlit application (app.py) loads the saved model artifact from outputs/models/best_model.joblib and provides an interactive form for predicting vehicle prices. Users input:

- Car make, body style, manufacture year, and odometer reading
- Sale category, fuel type, drive train, and sales branch
- Original retail price, anticipated sale date, compliance date, and age in months

The application applies the same FeatureBuilder transformations used during training and returns a predicted sale price.

## Configuration

All project constants are defined in src/datium_price_prediction/config.py:

- RANDOM_STATE: 42 (used across all randomized operations)
- TRAIN_PATH, TEST_PATH: paths to the .rpt data files
- OUTPUT_DIR, EDA_DIR, MODEL_DIR, PREDICTION_DIR, LOG_DIR: output directory paths
- TARGET_COL: "Sold_Amount"
- FORBIDDEN_FEATURES: list of valuation columns excluded from modeling
- ID_LIKE_COLUMNS: VIN and EngineNum, excluded to prevent overfitting

## Outputs

### outputs/eda/

- data_quality_summary.json: train/test shape, missing value counts, date ranges, cardinality, and train-test distribution drift scores
- eda_dashboard.png: four-panel overview of target distribution and key relationships
- missingness_profile.png: bar chart of top missing features
- segment_landscape.png: price distribution by make and body style vs sale category heatmap
- train_test_shift.png: side-by-side comparison of category distributions between train and test
- correlation_focus.png: correlation heatmap for top numeric features

### outputs/models/

- best_model.joblib: serialized model artifact containing the trained pipeline and fitted FeatureBuilder
- validation_results.csv: per-model validation metrics
- validation_results.md: same results in markdown format
- run_summary.json: final model name, row counts, feature count, and test metrics
- Residual plots and segment diagnostic CSV files

### outputs/predictions/

- test_predictions.csv: predicted Sold_Amount for each row in the test set

### logs/

- experiments.jsonl: structured log of all experiment runs with timestamps, metrics, and parameters
- experiments.csv: flat CSV version of the experiment log
