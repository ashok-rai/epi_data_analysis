# COVID-19 Daily Deaths and Excess Mortality Forecasting

End-to-end machine-learning study that predicts COVID-19 daily deaths and excess mortality during the January 2022 Omicron wave, using historical pandemic data from 2020–2021.

The project treats the Omicron period as a true out-of-time test: models are trained on earlier waves and evaluated on January 2022. This mirrors the way production forecasting systems are validated and makes the results relevant for time-sensitive ML applications.

## Scope

### Regions
- United Kingdom
- Germany
- Switzerland
- Hamburg, Germany

### Prediction targets
- COVID-19 daily deaths
- Excess mortality

## Objective

Investigate whether historical COVID-19 indicators can predict mortality outcomes during a future pandemic wave. The focus is on:

- Time-based train/test splits
- Feature engineering with lagged variables and rolling windows
- Comparing interpretable and ensemble regression models
- Evaluating with MAE, RMSE, R², and MAPE
- Interpreting feature importance
- Understanding model generalisation and overfitting

## Data

### Our World in Data (OWID)

The compact OWID COVID-19 dataset is loaded directly from the public OWID catalog:

```
https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv
```

Source: [Our World in Data — COVID-19 dataset](https://ourworldindata.org/covid-cases)

This dataset contains daily country-level indicators such as cases, deaths, hospitalisations, ICU patients, vaccination, reproduction rate, stringency, GDP per capita, and excess mortality.

### RKI data for Hamburg

The Hamburg notebook uses the Robert Koch Institute (RKI) merged dataset provided for this analysis. Place the file in the `data/` folder:

```
data/rki_merged_all_ages_ENG.csv
```

## Prediction setup

The project uses a chronological train/test split.

- **Training period:** historical observations from 2020–2021
- **Test period:** January 2022 — the Omicron wave

This prevents future observations from leaking into the training data.

## Data preprocessing

Each notebook performs the following steps:

- Convert date columns to datetime
- Filter by country or state
- Select relevant COVID-19 variables
- Handle missing values
- Create lagged features (e.g., 14-day lag for the biological delay between cases and deaths)
- Create rolling averages and trend features
- Compute case fatality rate (CFR)
- Add vaccination and healthcare indicators

Example engineered features:

- `cases_lag_14`
- `hosp_lag_14` / `hosp_patients_lag_14`
- `icu_patients_lag_14`
- `deaths_trend_14`
- `cases_trend_14`
- `cfr`
- `vaccination_rate`
- `stringency`

## Models implemented

1. **Linear Regression** — baseline
2. **Decision Tree Regressor** — with depth analysis for overfitting
3. **Random Forest Regressor** — ensemble of trees
4. **XGBoost Regressor** — gradient boosting

## Evaluation metrics

| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error |
| RMSE   | Root Mean Squared Error |
| R²     | Coefficient of determination |
| MAPE   | Mean Absolute Percentage Error |

For MAE, RMSE, and MAPE: lower is better.  
For R²: higher is better.

## Results

### United Kingdom — COVID-19 daily deaths

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 223.70 | 252.83 | -84.64 | 101.49 |
| Decision Tree | 47.90 | 51.66 | -2.58 | 21.68 |
| Random Forest | 32.96 | 38.38 | -0.97 | 15.21 |
| XGBoost | 44.46 | 51.70 | -2.58 | 19.45 |

**Key takeaways:** The Omicron wave is a challenging test for the UK; even the best model (Random Forest) produces a negative R². This highlights the value of a simple baseline and the difficulty of extrapolating to a new variant wave.

### Germany — COVID-19 daily deaths

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 23.65 | 26.28 | -0.50 | 18.42 |
| Decision Tree | 14.83 | 18.44 | 0.26 | 12.55 |
| Random Forest | 13.56 | 15.20 | 0.50 | 10.81 |
| XGBoost | 26.38 | 31.12 | -1.10 | 19.42 |

**Key takeaways:** Random Forest generalises best. XGBoost overfits the training period, showing that more complex models do not always win.

### Switzerland — COVID-19 daily deaths

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 7.29 | 9.00 | -3.04 | 57.51 |
| Decision Tree | 13.39 | 14.31 | -9.20 | 105.70 |
| Random Forest | 3.87 | 4.61 | -0.06 | 29.80 |
| XGBoost | 6.25 | 7.33 | -1.68 | 50.21 |

**Key takeaways:** Random Forest clearly outperforms, while the linear and tree models struggle. The small scale of Swiss daily deaths means small errors translate into large percentage errors.

### Hamburg, Germany — COVID-19 daily deaths

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 27.35 | 31.98 | -7.44 | 79.90 |
| Decision Tree | 10.56 | 13.82 | -0.58 | 27.40 |
| Random Forest | 8.64 | 11.91 | -0.17 | 23.40 |
| XGBoost | 7.50 | 10.48 | 0.09 | 20.80 |

**Key takeaways:** XGBoost gives the lowest MAE and a small positive R². This is the only region where the ensemble booster beats the tree and forest models.

### United Kingdom — Excess mortality

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 0.78 | 0.92 | -3.88 | 246.13 |
| Decision Tree | 1.99 | 2.04 | -23.06 | 474.14 |
| Random Forest | 2.14 | 2.18 | -26.67 | 508.11 |
| XGBoost | 1.98 | 2.04 | -23.06 | 464.51 |

**Key takeaways:** Linear Regression is the most robust. Tree-based models overfit, producing large negative R² values on the test set.

### Germany — Excess mortality

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 1.40 | 1.46 | -3.31 | 600.50 |
| Decision Tree | 2.22 | 2.32 | -9.84 | 940.24 |
| Random Forest | 2.23 | 2.33 | -9.88 | 941.97 |
| XGBoost | 1.89 | 1.98 | -6.89 | 811.94 |

**Key takeaways:** Linear Regression is the best-performing model. All models find the Omicron excess-mortality signal hard to capture, which is expected for a single-wave holdout.

### Switzerland — Excess mortality

| Model | MAE | RMSE | R² | MAPE |
|-------|-----|------|----|------|
| Linear Regression | 0.78 | 0.88 | -0.95 | 3540.54 |
| Decision Tree | 2.75 | 2.97 | -21.40 | 17600.05 |
| Random Forest | 1.09 | 1.33 | -3.47 | 8901.84 |
| XGBoost | 1.60 | 1.73 | -6.58 | 9031.39 |

**Key takeaways:** Linear Regression has the lowest error. MAPE is very high because excess mortality in the test period is close to zero on many days.

## Overall findings

1. **Model complexity does not guarantee better performance.**
   Linear Regression is often the most robust, while Random Forest, Decision Trees, and XGBoost overfit the historical training waves.

2. **Tree depth strongly affects generalisation.**
   Deeper trees achieve near-zero training error but much higher test error, making the bias-variance trade-off explicit.

3. **Healthcare and vaccination features are consistently important.**
   `hosp_patients`, `icu_patients`, `vaccination_rate`, and `deaths_trend_14` appear as top predictors across regions.

4. **January 2022 was a genuinely difficult forecast window.**
   Negative R² values on several targets show that the Omicron wave was not well predicted from earlier waves. This is reported transparently as part of the evaluation rather than hidden.

## Visualisations

Each notebook includes:

- Train/test split visualisation
- Actual vs. predicted time series
- Decision-tree depth analysis
- Feature importance
- Residual analysis
- Model comparison charts

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib / Seaborn
- Scikit-learn
- XGBoost
- Jupyter Notebook

## Project structure

```
.
├── data/
│   ├── rki_merged_all_ages_ENG.csv
│   └── README.md
├── bundesland/
│   └── hamburg_covid_prediction.ipynb
├── deaths/
│   ├── germany_deaths.ipynb
│   ├── switzerland_deaths.ipynb
│   └── uk_deaths.ipynb
├── excess_mortality/
│   ├── germany_em.ipynb
│   ├── switzerland_em.ipynb
│   └── uk_em.ipynb
├── README.md
└── requirements.txt
```

The OWID dataset is loaded at runtime from the public OWID catalog and is not stored in the repository.

## Running the project

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Ensure the `data/` directory contains `rki_merged_all_ages_ENG.csv` for the Hamburg analysis.

3. Open any notebook and run the cells. The OWID data will be fetched automatically.

## Limitations

- Models are trained on historical pandemic data and evaluated specifically on January 2022.
- COVID-19 reporting patterns vary by country and over time.
- Mortality depends on many factors not captured in the features.
- Negative R² values in several experiments indicate limited generalisation to the Omicron test period.
- The UK and Switzerland daily-death notebooks use raw `new_deaths`; using a smoothed target may improve the baseline and linear-regression performance.

## Future improvements

- Time-series cross-validation instead of a single split
- Hyperparameter search (GridSearchCV, Optuna)
- Feature scaling and stationarity checks
- Dedicated forecasting models (ARIMA, Prophet, neural approaches)
- Modular code with scikit-learn Pipelines
- Automated retraining and monitoring workflow

## Author

Built and documented by Ashok.
