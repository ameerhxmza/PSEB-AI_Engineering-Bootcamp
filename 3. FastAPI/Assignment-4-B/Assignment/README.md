# Mobile Price Prediction Model

An exploratory machine-learning project that analyzes mobile phone specifications and compares regression models for predicting device prices.

## Project contents

- `Mobile_Price_Prediction.ipynb` — a Jupyter notebook covering data checks, preprocessing, feature engineering, exploratory and statistical analysis, model comparison, hyperparameter tuning, and model diagnostics.
- `Mobile Price Prediction Datatset.csv` — the source dataset containing 836 device records. The original filename is retained so the notebook can locate it as written.

## Objective

Estimate a mobile phone's listed price in Indian rupees (INR) from its specifications and brand. This is a supervised regression task: `Price` is the continuous target, while device details such as brand, ratings, RAM, ROM, screen size, camera resolution, and battery capacity are the input features.

## Methodology

The notebook walks through:

1. Dataset schema and data-quality checks, including missing values and duplicates.
2. Domain-informed imputation and feature engineering for brand groups and hardware metrics.
3. Exploratory visualizations and statistical tests of price relationships.
4. An 80/20 train/test split and comparison of nine regression approaches, including linear models, tree ensembles, and XGBoost.
5. Cross-validation, hyperparameter tuning of leading candidates, and prediction/residual and feature-importance diagnostics.

The notebook reports evaluation results when run; this repository does not include a separately deployed prediction service.

## Run the notebook

1. Install Python and Jupyter Notebook or JupyterLab.
2. Install the notebook dependencies:

   ```bash
   python -m pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost jupyter
   ```

3. Start Jupyter in the project directory and open `Mobile_Price_Prediction.ipynb`.
4. Run the cells from top to bottom. Keep the CSV beside the notebook; the notebook searches for the original dataset filename.

## Notes

- The dataset's original filename contains the spelling `Datatset`; it is intentionally unchanged to match the notebook.
- The project is for analysis and model evaluation. Predictions are estimates based on this dataset and should not be treated as guaranteed market prices.
