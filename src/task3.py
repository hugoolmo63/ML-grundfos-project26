from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# 1. Load and clean the case 2 data:
ROOT = Path(__file__).resolve().parent.parent
data_p = ROOT / "data" / "case2"
fig_dir = ROOT / "report" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

train2 = pd.read_csv(data_p / "train2.csv")
test2 = pd.read_csv(data_p / "test2.csv")


def clean_case2_data(data, name):
    rows_before = len(data)
    valid_states = data["operating_state"].isin(["stable", "transient"])
    data = (
        data.loc[valid_states]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    print(f"{name}: retained {len(data):,} of {rows_before:,} rows after cleaning")
    return data


train2 = clean_case2_data(train2, "train2")
test2 = clean_case2_data(test2, "test2")

assert set(train2["pump_id"]).isdisjoint(set(test2["pump_id"])), (
    "Case 2 train and test data must contain different pumps."
)


# 2. Engineer features and keep pump/time identifiers out of the model:
def add_case2_features(data):
    data = data.copy()
    data["delta_p"] = data["outlet_pressure_bar"] - data["inlet_pressure_bar"]

    eps = 1e-6
    speed_krpm = data["speed_rpm"] / 1000.0
    data["power_to_dp"] = data["power_w"] / (data["delta_p"].abs() + eps)
    data["dp_over_n2"] = data["delta_p"] / (speed_krpm**2 + eps)
    data["power_over_n3"] = data["power_w"] / (speed_krpm**3 + eps)
    data["head_over_n2"] = data["measured_head_m"] / (speed_krpm**2 + eps)

    angular_speed = 2.0 * np.pi * data["speed_rpm"] / 60.0
    data["mech_power_w"] = data["torque_nm"] * angular_speed
    return data


train2 = add_case2_features(train2)
test2 = add_case2_features(test2)

target = "flow_m3_h"
excluded_features = {target, "pump_id", "elapsed_s"}
feature_columns = [
    column for column in train2.columns if column not in excluded_features
]

X_train = train2[feature_columns]
y_train = train2[target].to_numpy()
groups = train2["pump_id"]

X_test = test2[feature_columns]
y_test = test2[target].to_numpy()

categorical_features = ["operating_state"]
numeric_features = [
    column for column in feature_columns if column not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_features,
        ),
    ],
    remainder="drop",
)


# 3. Tune a histogram-based gradient boosting model with pump-grouped CV:
n_groups = groups.nunique()
if n_groups < 2:
    raise ValueError("Group cross-validation requires at least two training pumps.")

group_cv = GroupKFold(n_splits=n_groups)

baseline_scores = cross_val_score(
    DummyRegressor(strategy="mean"),
    X_train,
    y_train,
    cv=group_cv,
    groups=groups,
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
)
print(f"Group CV baseline RMSE: {-baseline_scores.mean():.4f} m³/h")

task3_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            HistGradientBoostingRegressor(
                random_state=42,
                early_stopping=False,
            ),
        ),
    ]
)

parameter_grid = {
    "model__learning_rate": [0.05, 0.1],
    "model__max_iter": [100, 200],
    "model__max_leaf_nodes": [15, 31],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 1.0, 10.0],
}

search = GridSearchCV(
    estimator=task3_pipeline,
    param_grid=parameter_grid,
    scoring="neg_root_mean_squared_error",
    cv=group_cv,
    n_jobs=1,
    refit=True,
    return_train_score=True,
)
search.fit(X_train, y_train, groups=groups)

extra_trees_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            ExtraTreesRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_leaf=10,
                max_features=1.0,
                bootstrap=True,
                max_samples=0.5,
                random_state=42,
                n_jobs=1,
            ),
        ),
    ]
)
extra_trees_scores = cross_val_score(
    extra_trees_pipeline,
    X_train,
    y_train,
    cv=group_cv,
    groups=groups,
    scoring="neg_root_mean_squared_error",
    n_jobs=1,
)

model_cv_rmse = {
    "HistGradientBoosting": float(-search.best_score_),
    "ExtraTrees": float(-extra_trees_scores.mean()),
}
best_model_name = min(model_cv_rmse, key=model_cv_rmse.get)

print(f"Training pumps used for GroupKFold: {n_groups}")
print(f"Best Group CV RMSE: {-search.best_score_:.4f} m³/h")
print("Best hyperparameters:", search.best_params_)
print(f"ExtraTrees Group CV RMSE: {-extra_trees_scores.mean():.4f} m³/h")
print("Group CV model comparison:", model_cv_rmse)
print(f"Selected model by Group CV RMSE: {best_model_name}")


# 4. Evaluate the selected model once on the held-out test pumps:
if best_model_name == "HistGradientBoosting":
    best_model = search.best_estimator_
else:
    best_model = extra_trees_pipeline.fit(X_train, y_train)

test_predictions = best_model.predict(X_test)
baseline_prediction = np.full_like(y_test, y_train.mean(), dtype=float)


def regression_metrics(y_true, prediction):
    errors = y_true - prediction
    return {
        "RMSE (m³/h)": np.sqrt(mean_squared_error(y_true, prediction)),
        "MAE (m³/h)": mean_absolute_error(y_true, prediction),
        "R2": r2_score(y_true, prediction),
        "Max absolute error (m³/h)": np.max(np.abs(errors)),
    }


test_results = pd.DataFrame(
    {
        "training-mean baseline": regression_metrics(y_test, baseline_prediction),
        best_model_name: regression_metrics(y_test, test_predictions),
    }
).T
print("\nHeld-out test results:")
print(test_results.round(4).to_string())

test_states = test2["operating_state"].to_numpy()
print("\nHeld-out test results by operating state:")
for state in ("stable", "transient"):
    state_mask = test_states == state
    state_metrics = regression_metrics(
        y_test[state_mask],
        test_predictions[state_mask],
    )
    print(f"\n{state} (n={state_mask.sum():,}):")
    print(pd.Series(state_metrics).round(4).to_string())


# 5. Plot absolute prediction error against the true flow:
absolute_errors = np.abs(y_test - test_predictions)

plt.figure(figsize=(9, 5))
state_colors = {"stable": "tab:blue", "transient": "tab:orange"}
for state, color in state_colors.items():
    state_mask = test_states == state
    plt.scatter(
        y_test[state_mask],
        absolute_errors[state_mask],
        s=8,
        alpha=0.25,
        color=color,
        label=f"{state} (n={state_mask.sum():,})",
        rasterized=True,
    )
plt.xlabel("True flow Q (m³/h)")
plt.ylabel("Absolute error |Q - predicted Q| (m³/h)")
plt.title("Task 3: Test error versus flow")
plt.legend(title="Operating state")
plt.tight_layout()
plt.savefig(fig_dir / "task3_test_error_vs_flow.png", dpi=300, bbox_inches="tight")
plt.show()
