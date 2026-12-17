# Grundfos Pump Flow Prediction

Machine learning project exploring pump power and predicting water flow from simulated Grundfos pump measurements. The analysis is organized as Jupyter notebooks for exploratory data analysis and Tasks 0-3.

## Project tasks

- **EDA and cleaning:** inspect and clean the Case 1 and Case 2 datasets and create visualizations.
- **Task 0:** recover a polynomial pump-power relationship from speed and flow.
- **Task 1:** predict Case 1 flow with linear regression and engineered features.
- **Task 2:** compare Case 1 regression approaches, including custom and reference decision trees and neural networks, plus XGBoost.
- **Task 3:** predict Case 2 flow for pumps held out from training, using pump-grouped cross-validation.

## Repository layout

```text
data/                         Course-provided CSV files (not tracked by Git)
notebooks/
  eda_and_cleaning.ipynb      Exploratory analysis and cleaning
  task0.ipynb                 Pump-power polynomial regression
  task1.ipynb                 Case 1 linear regression
  task2_decision_tree.ipynb    Decision-tree models
  task2_neural_network.ipynb   Neural-network models
  task2_XGBoost.ipynb          XGBoost model
  task3.ipynb                  Case 2 flow prediction
report/figures/               Saved report figures
src/FeatureSelector.py        Shared feature-selection utility
requirements.txt              Python dependencies
```

## Data

The CSV data are supplied separately and are excluded from this repository. Place them in the following locations before running the notebooks:

```text
data/
  case1/
    train1.csv
    test1.csv
  case2/
    train2.csv
    test2.csv
```

The course project brief is also distributed separately. It describes the formal requirements for each task.

## Setup

Use Python with `pip` and create an environment from the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`. Open the notebooks in Jupyter or VS Code and select the environment's Python kernel.

## Running the notebooks

Run `eda_and_cleaning.ipynb` first to inspect the datasets, then run the task notebooks as needed. Each task notebook loads its own data. Some Task 2 notebooks perform repeated cross-validation searches and can take substantial time to finish.

Saved figures are written to `report/figures/`; rerunning a plot cell overwrites its fixed output filename.
