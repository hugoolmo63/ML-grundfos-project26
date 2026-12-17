# Grundfos Pump Flow Prediction

This repository contains the Python and Jupyter notebook work for the IT University of Copenhagen Machine Learning Fall 2026 pump-flow project. It uses simulated Grundfos pump measurements to recover a power relationship and predict water flow in two settings: Case 1 has stable flow and pump models shared between the train and test sets; Case 2 includes transient flow and holds out different pumps for testing.

## Project tasks

- **EDA and cleaning:** inspect both cases, clean the data, and create exploratory visualizations.
- **Task 0:** use polynomial features of speed (converted from rpm to krpm) and flow to model pump power; select terms and evaluate on the Case 1 test set.
- **Task 1:** establish a Case 1 linear-regression baseline for flow using pump measurements and engineered features.
- **Task 2:** compare Case 1 flow models. The decision tree and feed-forward neural network each have a from-scratch implementation and a library reference implementation (scikit-learn and PyTorch, respectively). XGBoost is also explored.
- **Task 3:** predict Case 2 flow for unseen pumps. Features are engineered from the pump measurements; pump IDs and elapsed time are excluded as predictors. Feature selection and model comparison use pump-grouped cross-validation, with the held-out test pumps used for final evaluation. Histogram gradient boosting and Extra Trees are compared.

## Repository layout

```text
data/                         Course-provided CSV files (not tracked by Git)
notebooks/
  eda_and_cleaning.ipynb      Exploratory analysis and cleaning
  task0.ipynb                 Pump-power polynomial regression
  task1.ipynb                 Case 1 linear-regression baseline
  task2_decision_tree.ipynb    Custom and scikit-learn decision trees
  task2_neural_network.ipynb   NumPy and PyTorch neural networks
  task2_XGBoost.ipynb          Case 1 XGBoost model
  task3.ipynb                  Case 2 prediction for unseen pumps
report/
  figures/                    Notebook figures
  final_figs/                 Selected, combined report figures
src/FeatureSelector.py        Shared feature-selection utility
requirements.txt              Python dependencies
```

## Data

The CSV files are supplied with the course and are ignored by Git. Place them in these locations before running the notebooks:

```text
data/
  case1/
    train1.csv
    test1.csv
  case2/
    train2.csv
    test2.csv
```

The assignment PDF, `ProjectDescription2026_MachineLearning.pdf`, is also excluded from Git. Refer to it for the full scientific and submission requirements.

## Setup

Create and activate a virtual environment from the repository root, then install the pinned dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Running the notebooks

Run Jupyter with the `notebooks/` directory as its working directory so the notebooks' relative data paths resolve consistently:

```bash
cd notebooks
jupyter lab
```

In VS Code, select the environment's Python kernel and set the notebook working directory to `notebooks/`. Run `eda_and_cleaning.ipynb` to explore the data, then run the task notebooks as needed; each task notebook loads its own data. Some Task 2 notebooks perform repeated cross-validation searches and can take substantial time. Figures are saved under `report/figures/` and selected report-ready figures under `report/final_figs/`.

The course submission also requires a separate PDF report and a ZIP containing the project source code; see the assignment PDF for the report format and page limit.
