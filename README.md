# Energy Efficiency Predictor (Regression)

Implements a sklearn gradient-boosted regressor to predict a building's Heating Load and Cooling Load (in kWh/m²) based on its structural parameters.

### Machine Learning Workflow

1. Data Acquisition: Fetched data-set from https://archive.ics.uci.edu/dataset/242/energy+efficiency 
2. Feature Engineering & Renaming: Mapped feature names (`X1`-`X8`) and targets (`Y1`-`Y2`) to human-readable names detailing building parameters (e.g., *Relative Compactness*, *Glazing Area*).
3. Preprocessing: Set up a robust validation split and a scaling step via `StandardScaler` inside an sklearn `Pipeline` to prevent data leakage.
4. Model Architecture: Employed a `MultiOutputRegressor` wrapping `GradientBoostingRegressor` to predict both targets simultaneously.
5. Hyperparameter Optimization: Used 5-Fold Cross-Validation via `GridSearchCV` to optimize estimators, learning rates, and tree depths.
6. Evaluation: Assessed out-of-sample performance using Mean Squared Error (MSE) and analyzed prediction deviations with parity plots.

### How to run 

Open w/ Google Colab 
