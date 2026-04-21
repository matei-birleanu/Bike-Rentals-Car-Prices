# Regression on Real-World Datasets: Bike Rentals & Car Prices

End-to-end machine learning pipeline covering exploratory data analysis, feature engineering, and regression model comparison on two Romanian-language datasets.

## Datasets

### Bike Rental (Inchiriere Biciclete)
Hourly bike rental records over two years. The goal is to predict the **total number of rentals per hour** based on weather conditions, seasonality, and calendar features.

| Split | File | Rows |
|-------|------|------|
| Train | `train_split.csv` | ~7,000 |
| Eval  | `eval_split.csv`  | ~2,500 |

Key features: temperature, humidity, wind speed, season, weather type, working day flag.

### Autovit (Car Listings)
Scraped from [autovit.ro](https://www.autovit.ro), this dataset contains used car listings with rich metadata. The goal is to predict the **listing price (EUR)**.

| Split | File | Rows |
|-------|------|------|
| Train | `train_cars_listings.csv` | ~16,000 |
| Val   | `val_cars_listings.csv`   | ~4,000  |

Key features: manufacturing year, mileage (km), horsepower, engine displacement, fuel type, brand, transmission, body type, emission standard.

## Pipeline Overview

The project is structured in three stages, each building on the previous one:

### Stage 1 -- Exploratory Data Analysis (`4.1/`)

Generates visualizations to understand each dataset:

- Target distribution analysis
- Correlation matrices (top features vs target)
- Missing values heatmaps
- Time series & seasonal patterns (bikes)
- Categorical feature impact on price (cars)
- Scatter plots: year/km/power vs price (cars)
- Temperature/weather impact on rentals (bikes)
- Outlier detection via IQR

Output: PNG plots in `4.1/grafice_biciclete/` and `4.1/grafice_autovit/`.

### Stage 2 -- Preprocessing (`4.2/`)

Transforms raw data into model-ready features:

- **Missing value imputation** -- median for numeric, mode for categorical
- **Feature encoding** -- one-hot encoding (bikes), label encoding (cars)
- **Standardization** -- z-score normalization of numeric features
- **Feature selection** -- univariate F-regression, top-k features
- **Discretization** -- binning of continuous variables (bikes)

Saves fitted transformers (`.pkl`) for consistent train/eval processing. Output in `4.2/biciclete/` and `4.2/autovit/`.

### Stage 3 -- Model Training & Evaluation (`4.3/`)

Trains and compares **6 regression models** with hyperparameter tuning via `RandomizedSearchCV` (5-fold cross-validation):

| Model | Type | Key Hyperparameters |
|-------|------|---------------------|
| Linear Regression | Baseline | `fit_intercept` |
| Random Forest | Ensemble | `n_estimators`, `max_depth`, `max_features` |
| Gradient Boosting (SE) | Boosting | `learning_rate`, `max_depth`, `n_estimators`, `subsample` |
| Gradient Boosting (Quantile) | Boosting | Same + `alpha` (quantile parameter) |
| SVR | Kernel-based | `kernel`, `C`, `epsilon`, `gamma` |
| Quantile Regressor | Linear quantile | `alpha` (L1 regularization), `quantile`, `solver` |

Evaluation metrics: **MSE**, **MAE**, **R^2** (cross-validation mean +/- std and validation set).

## Results

### Bike Rental -- Best: Gradient Boosting (Squared Error)

| Model | CV R^2 | Val R^2 | Val MAE |
|-------|--------|---------|---------|
| Gradient Boosting (SE) | 0.291 +/- 0.032 | **0.293** | 111.9 |
| Random Forest | 0.281 +/- 0.035 | 0.288 | 111.4 |
| SVR (RBF) | 0.256 +/- 0.032 | 0.247 | 107.8 |
| Linear Regression | 0.254 +/- 0.030 | 0.254 | 116.6 |
| GB (Quantile) | 0.232 +/- 0.032 | 0.233 | 107.5 |
| Quantile Regressor | 0.194 +/- 0.019 | 0.196 | 113.3 |

R^2 ~ 0.29 reflects the inherent unpredictability of human behavior in bike sharing (spontaneous decisions, events, promotions). Tree-based models still outperform linear baselines by ~15%.

### Autovit (Car Prices) -- Best: Gradient Boosting (Quantile)

| Model | CV R^2 | Val R^2 | Val MAE (EUR) |
|-------|--------|---------|---------------|
| GB (Quantile, alpha=0.60) | 0.905 +/- 0.051 | **0.933** | 3,543 |
| Gradient Boosting (SE) | 0.907 +/- 0.048 | 0.924 | 3,393 |
| Random Forest | 0.889 +/- 0.053 | 0.922 | 3,609 |
| Linear Regression | 0.664 +/- 0.047 | 0.695 | 8,875 |
| SVR (Linear) | 0.605 +/- 0.049 | 0.614 | 7,765 |
| Quantile Regressor | 0.552 +/- 0.047 | 0.556 | 8,035 |

R^2 = 0.93 -- the quantile loss function (alpha=0.60) outperforms squared error because car prices have a heavily right-skewed distribution (luxury cars as outliers), making quantile regression more robust.

## Project Structure

```
.
├── solve.py                          # Main entry point (menu-driven)
├── helper.py                         # Utility functions (EDA, preprocessing, training)
├── requirements.txt                  # Python dependencies
├── train_split.csv                   # Bike rental training data
├── eval_split.csv                    # Bike rental evaluation data
├── train_cars_listings.csv           # Autovit training data
├── val_cars_listings.csv             # Autovit validation data
├── 4.1/
│   ├── grafice_biciclete/            # EDA plots -- bike rentals
│   └── grafice_autovit/              # EDA plots -- car prices
├── 4.2/
│   ├── biciclete/                    # Preprocessed data + fitted transformers
│   └── autovit/                      # Preprocessed data + fitted transformers
└── 4.3/
    ├── biciclete/                    # Model results (CSV + JSON)
    └── autovit/                      # Model results (CSV + JSON)
```

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python solve.py
```

Interactive menu:

| Option | Description |
|--------|-------------|
| 1 | EDA only (generates plots) |
| 2 | Preprocessing only (generates processed CSVs and fitted transformers) |
| 3 | ML training only (requires preprocessed data from option 2) |
| 4 | Full pipeline (EDA + Preprocessing + ML) |

## Tech Stack

- **pandas** / **numpy** -- data manipulation
- **matplotlib** / **seaborn** -- visualization
- **scikit-learn** -- preprocessing, model training, hyperparameter tuning, evaluation

## Key Takeaways

- **Loss function choice matters**: squared error works best for normally distributed targets (bike rentals), while quantile loss excels on skewed distributions with outliers (car prices).
- **Tree-based ensembles dominate** both datasets, with Gradient Boosting consistently ranking first.
- **Linear models are surprisingly competitive** on the car dataset (R^2 = 0.70) due to strong linear relationships (depreciation by year/mileage), but fail to capture complex interactions.
- **SVR underperforms** on both tabular datasets -- kernel methods struggle with medium-dimensionality structured data.
- **All models show minimal overfitting** (CV-to-validation gap < 3%), indicating sound cross-validation methodology.
