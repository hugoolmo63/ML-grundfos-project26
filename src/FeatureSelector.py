"""Feature selection for single-target regressors, including custom NumPy models.

Use training data only. Scores compare subsets on reused CV folds; they are
selection scores, not an unbiased estimate of final generalization performance.
Evaluate the chosen features and tuned model on a separate test set.
"""
from copy import deepcopy
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class FeatureSelector:
    """Select named features with stepwise search, elbows, or scaled Lasso.

    Supply an unfitted estimator, or ``model_factory(n_features)`` returning a
    fresh model. For nn.Model, pass ``fit_params={"iteration": 1000}`` and
    ``scale=True``. Factories should use fixed seeds for reproducible scores.
    AIC/BIC always use Gaussian linear regression, independently of estimator.
    Existing estimator/X/y positional calls remain supported.
    """

    def __init__(self, estimator=None, X: pd.DataFrame = None, y=None,
                 cv=None, groups=None, *, model_factory=None, fit_params=None,
                 scale=False, random_state=42):
        
        if (estimator is None) == (model_factory is None):
            raise ValueError("Supply exactly one of estimator or model_factory.")
        
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError("X must be a nonempty DataFrame with unique feature names.")
        
        values = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)

        if target.ndim == 2 and target.shape[1] == 1:
            target = target.ravel()

        if target.ndim != 1 or len(target) != len(X):
            raise ValueError("y must contain one target per row of X.")
        
        if not np.isfinite(values).all() or not np.isfinite(target).all():
            raise ValueError("X and y must contain finite numeric values.")
        
        self.estimator = estimator
        self.model_factory = model_factory
        self.X = X.astype(float).copy()
        self.y = target.copy()
        self.groups = groups
        self.random_state = random_state

        self.cv = KFold(n_splits=5 if cv is None else cv, shuffle=True,
                        random_state=random_state) if cv is None or isinstance(cv, int) else cv
        
        self.splits_ = list(self.cv.split(self.X, self.y, groups)
                            if hasattr(self.cv, "split") else self.cv)
        
        if not self.splits_:
            raise ValueError("cv must provide at least one train/validation split.")
        
        self.fit_params = dict(fit_params or {})
        self.scale = scale
        self.results_ = None
        self.histories_ = {}
        self._scores = {}

    def _new_model(self, n_features):
        if self.model_factory is not None:
            return self.model_factory(n_features)
        try:
            return clone(self.estimator)
        except TypeError:
            return deepcopy(self.estimator)

    def score(self, features: list[str], criterion: str = "CV RMSE") -> float:
        """Return mean fold RMSE or linear AIC/BIC (lower is better)."""
        if criterion not in ("CV RMSE", "AIC", "BIC"):
            raise ValueError("criterion must be 'CV RMSE', 'AIC', or 'BIC'.")
        features = list(features)
        if len(set(features)) != len(features) or any(f not in self.X for f in features):
            raise ValueError("Features must be unique columns of X.")
        if not features:
            return float("inf")
        # Canonical ordering makes cached subsets independent of search direction.
        features = [f for f in self.X.columns if f in features]
        key = (criterion, tuple(features))
        if key in self._scores:
            return self._scores[key]
        X = self.X[features]
        if criterion == "CV RMSE":
            scores = []
            for train, valid in self.splits_:
                x_train, x_valid = X.iloc[train], X.iloc[valid]
                if self.scale:
                    scaler = StandardScaler().fit(x_train)
                    x_train = pd.DataFrame(scaler.transform(x_train), columns=features,
                                           index=x_train.index)
                    x_valid = pd.DataFrame(scaler.transform(x_valid), columns=features,
                                           index=x_valid.index)
                model = self._new_model(len(features))
                model.fit(x_train, self.y[train], **self.fit_params)
                pred = np.asarray(model.predict(x_valid), dtype=float)
                if pred.ndim == 2 and pred.shape[1] == 1:
                    pred = pred.ravel()
                if pred.shape != self.y[valid].shape or not np.isfinite(pred).all():
                    raise ValueError("Model must predict one finite value per validation row.")
                scores.append(np.sqrt(np.mean((self.y[valid] - pred) ** 2)))
            result = float(np.mean(scores))
        else:
            fitted = LinearRegression().fit(X, self.y)
            rss = np.sum((self.y - fitted.predict(X)) ** 2)
            n = len(self.y)
            # Effective linear coefficient count, including the intercept.
            k = np.linalg.matrix_rank(np.column_stack([np.ones(n), X]))
            penalty = 2 * k if criterion == "AIC" else np.log(n) * k
            result = float(n * np.log(max(rss / n, np.finfo(float).tiny)) + penalty)
        self._scores[key] = result
        return result

    def _path(self, direction, criterion, stop_on_no_improvement):
        if direction not in ("forward", "backward"):
            raise ValueError("direction must be 'forward' or 'backward'.")
        selected = [] if direction == "forward" else list(self.X.columns)
        best = self.score(selected, criterion)
        history = []
        if selected:
            history.append({"Features": selected.copy(), "Feature count": len(selected), "Score": best})
        while len(selected) < len(self.X.columns) if direction == "forward" else len(selected) > 1:
            candidates = ([selected + [f] for f in self.X if f not in selected]
                          if direction == "forward" else
                          [[f for f in selected if f != removed] for removed in selected])
            value, subset = min(((self.score(s, criterion), s) for s in candidates),
                                key=lambda candidate: candidate[0])
            if stop_on_no_improvement and value >= best:
                break
            selected, best = subset, value
            history.append({"Features": selected.copy(), "Feature count": len(selected), "Score": best})
        return selected, pd.DataFrame(history)

    def stepwise(self, direction: str = "forward", criterion: str = "CV RMSE") -> list[str]:
        """Greedily add/remove features until the criterion stops improving."""
        selected, history = self._path(direction, criterion, True)
        self.histories_[f"{direction} {criterion}"] = history
        return selected

    def elbow(self, criterion: str = "CV RMSE", direction: str = "forward") -> list[str]:
        """Choose a knee on a full greedy path; fall back to its minimum score."""
        _, history = self._path(direction, criterion, False)
        history = history.sort_values("Feature count").reset_index(drop=True)
        self.histories_[f"elbow {direction} {criterion}"] = history
        counts, scores = history["Feature count"].to_numpy(), history["Score"].to_numpy()
        index = int(np.argmin(scores))
        if len(scores) >= 3 and scores[0] > scores[-1]:
            # For a decreasing convex curve, the knee is furthest below the
            # endpoint chord in normalized feature-count/score coordinates.
            x = (counts - counts[0]) / (counts[-1] - counts[0])
            y = (scores - scores[-1]) / (scores[0] - scores[-1])
            distances = (1 - x) - y
            candidate = int(np.argmax(distances))
            if 0 < candidate < len(scores) - 1 and distances[candidate] > 1e-8:
                index = candidate
        return list(history.iloc[index]["Features"])

    def lasso(self, fit_intercept: bool = True, max_iter: int = 100000, tol: float = 1e-8):
        """Return (features, chosen-model CV RMSE, fitted Lasso pipeline).

        Alpha is tuned with scaling fitted separately inside each CV fold.
        An empty selection has infinite score and is kept explicit.
        """
        if tol < 0:
            raise ValueError("tol must be nonnegative.")
        pipeline = make_pipeline(StandardScaler(), Lasso(fit_intercept=fit_intercept,
                                 max_iter=max_iter, random_state=self.random_state))
        # Broad fixed grid avoids learning a scaling transform outside CV.
        search = GridSearchCV(pipeline, {"lasso__alpha": np.logspace(-6, 3, 80)},
                              cv=self.splits_, scoring="neg_root_mean_squared_error")
        search.fit(self.X, self.y)
        model = search.best_estimator_
        features = list(self.X.columns[np.abs(model.named_steps["lasso"].coef_) > tol])
        self.lasso_model_ = model
        self.lasso_search_ = search
        return features, self.score(features), model

    def exhaustive(self, max_rmse_loss: float = 0.05) -> list[str]:
        """Score all 2**p - 1 nonempty subsets and apply the simplicity rule.

        Store every subset in exhaustive_results_, sorted by CV RMSE. This is
        intended for small feature sets: three features require seven subsets.
        Does not replace the latest compare() results or selected_features_.
        """
        if not np.isfinite(max_rmse_loss) or max_rmse_loss < 0:
            raise ValueError("max_rmse_loss must be finite and nonnegative.")
        rows = []
        for size in range(1, len(self.X.columns) + 1):
            for subset in combinations(self.X.columns, size):
                features = list(subset)
                rows.append({"Features": features, "Feature count": size,
                             "CV RMSE": self.score(features)})
        self.exhaustive_results_ = pd.DataFrame(rows).sort_values(
            "CV RMSE", kind="stable"
        ).reset_index(drop=True)
        return self._choose_features(self.exhaustive_results_, max_rmse_loss)

    def compare(self, include_info_criteria: bool = False, include_lasso: bool = False,
                include_exhaustive: bool = True) -> pd.DataFrame:
        """Compare subsets using the supplied regressor's CV RMSE.

        AIC/BIC are linear selection criteria, not scores for nonlinear models.
        These reused-fold scores guide selection; use held-out data for reporting.
        Exhaustive search includes all nonempty subsets by default. Disable with
        include_exhaustive=False for large feature sets (2**p - 1 subsets).
        """
        subsets = {"All features": list(self.X.columns)}
        for direction in ("forward", "backward"):
            subsets[f"{direction.title()} CV RMSE"] = self.stepwise(direction)
            subsets[f"Elbow {direction.title()} CV RMSE"] = self.elbow(direction=direction)
        if include_info_criteria:
            for criterion in ("AIC", "BIC"):
                for direction in ("forward", "backward"):
                    subsets[f"{direction.title()} {criterion}"] = self.stepwise(direction, criterion)
        if include_lasso:
            subsets["LassoCV"] = self.lasso()[0]
        rows = [{"Method": name, "Features": feats, "Feature count": len(feats),
                 "CV RMSE": self.score(feats)} for name, feats in subsets.items()]
        if include_exhaustive:
            self.exhaustive()
            for index, row in self.exhaustive_results_.iterrows():
                rows.append({"Method": f"Exhaustive subset {index + 1}", **row.to_dict()})
        self.results_ = pd.DataFrame(rows).sort_values("CV RMSE", kind="stable").reset_index(drop=True)
        self.best_features()
        return self.results_.copy(deep=True)

    def best_features(self, max_rmse_loss: float = 0.05) -> list[str]:
        """Choose the fewest features within a relative RMSE tolerance.

        Only subsets in the latest compare() results are considered. By default,
        accept RMSE <= 1.05 * the lowest RMSE, then minimize feature count.
        Break equal-size ties by RMSE. Set max_rmse_loss=0 for no RMSE loss.
        The reference is the overall minimum, avoiding cumulative degradation.
        """
        if not np.isfinite(max_rmse_loss) or max_rmse_loss < 0:
            raise ValueError("max_rmse_loss must be finite and nonnegative.")
        if self.results_ is None:
            self.compare()
        self.selected_features_ = self._choose_features(self.results_, max_rmse_loss)
        return self.selected_features_.copy()

    @staticmethod
    def _choose_features(results, max_rmse_loss):
        valid = results[
            np.isfinite(results["CV RMSE"])
            & (results["Feature count"] > 0)
        ]
        if valid.empty:
            raise ValueError("No nonempty subset has a finite CV RMSE.")
        threshold = valid["CV RMSE"].min() * (1 + max_rmse_loss)
        eligible = valid[valid["CV RMSE"] <= threshold]
        chosen = eligible.sort_values(
            ["Feature count", "CV RMSE"], kind="stable"
        ).iloc[0]
        return list(chosen["Features"])
