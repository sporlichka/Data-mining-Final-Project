"""GPG-006/007: fit regression models using the GPG-005 feature matrix.

Run from the repository root with ``python scripts/gpg_modeling.py baseline`` or
``python scripts/gpg_modeling.py models``. The reserved GPG-003 test file is never
opened here; GPG-008 owns final test evaluation and hyperparameter tuning.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ParameterSampler, train_test_split
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = PROCESSED / "models"
RESULTS = ROOT / "docs" / "results"
SEED = 42

HGB_PARAM_DISTRIBUTIONS = {
    "max_iter": [100, 150, 200, 250],
    "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "max_leaf_nodes": [15, 31, 47, 63],
    "l2_regularization": [0.0, 0.5, 1.0, 2.0, 5.0],
    "min_samples_leaf": [20, 50, 100],
}

# Narrower, more-regularized space: fewer leaves, larger leaf-size floor, stronger L2,
# capped iterations. Trades a little validation RMSE for a smaller train/validation gap.
HGB_PARAM_DISTRIBUTIONS_REGULARIZED = {
    "max_iter": [100, 150, 200],
    "learning_rate": [0.03, 0.05, 0.08],
    "max_leaf_nodes": [15, 31],
    "l2_regularization": [1.0, 2.0, 5.0, 10.0],
    "min_samples_leaf": [50, 100, 150],
}


def load_training_data(processed: Path = PROCESSED):
    """Read only the GPG-005 train matrix and its declared feature list."""
    matrix_path = processed / "cps_model_train_fe.csv.gz"
    metadata_path = processed / "model_features_fe.json"
    for path in (matrix_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Run notebooks/GPG-003_preprocessing.ipynb "
                "and notebooks/GPG-005_feature_engineering.ipynb first."
            )

    metadata = json.loads(metadata_path.read_text())
    features = metadata["features"]
    target = metadata["target"]
    weight = metadata["weight"]
    if not features or len(features) != len(set(features)):
        raise ValueError("Feature list is empty or contains duplicates.")
    frame = pd.read_csv(matrix_path)
    required = set(features) | {target, weight, "female"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"GPG-005 matrix is missing columns: {sorted(missing)}")
    x = frame[features]
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in x.dtypes):
        raise ValueError("All declared model features must be numeric.")
    x = x.to_numpy(dtype=np.float32, copy=True)
    y = frame[target].to_numpy(dtype=np.float64)
    weights = frame[weight].to_numpy(dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()):
        raise ValueError("Model matrix, target and weights must contain only finite values.")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Survey weights must be nonnegative with positive total weight.")
    if frame["female"].nunique() != 2:
        raise ValueError("Expected binary female column for stratified validation split.")
    return x, y, weights, frame["female"].to_numpy(), features, target


def validation_split(female, seed: int = SEED):
    """Hold out 20% of the *existing train* matrix, stratified by sex."""
    indices = np.arange(len(female))
    return train_test_split(indices, test_size=0.20, random_state=seed, stratify=female)


def model_catalog():
    """Fixed, untuned specifications. GPG-008 can tune these later."""
    return {
        "linear_regression": LinearRegression(),
        "decision_tree": DecisionTreeRegressor(
            max_depth=12, min_samples_leaf=50, random_state=SEED
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=60, max_depth=16, min_samples_leaf=20,
            max_features=0.7, max_samples=0.5, n_jobs=-1, random_state=SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=SEED
        ),
    }


def _metrics(y_true, predicted, weights):
    return {
        "mae": mean_absolute_error(y_true, predicted, sample_weight=weights),
        "rmse": np.sqrt(mean_squared_error(y_true, predicted, sample_weight=weights)),
        "r2": r2_score(y_true, predicted, sample_weight=weights),
    }


def _weighted_rmse(y_true, predicted, weights):
    return float(np.sqrt(mean_squared_error(y_true, predicted, sample_weight=weights)))


def tune_hgb(x, y, weights, fit_idx, n_iter: int = 10, n_splits: int = 3, seed: int = SEED,
             param_distributions: dict | None = None):
    """Randomized search over HGB params, scored by weighted RMSE on 3-fold CV
    taken *inside* fit_idx (never touches val_idx or the reserved test set)."""
    param_distributions = param_distributions or HGB_PARAM_DISTRIBUTIONS
    sampler = list(ParameterSampler(param_distributions, n_iter=n_iter, random_state=seed))
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    search_rows = []
    best = None
    for candidate, params in enumerate(sampler):
        fold_rmses = []
        for fold_fit, fold_val in kfold.split(fit_idx):
            fold_fit_rows, fold_val_rows = fit_idx[fold_fit], fit_idx[fold_val]
            model = HistGradientBoostingRegressor(random_state=seed, **params)
            model.fit(x[fold_fit_rows], y[fold_fit_rows], sample_weight=weights[fold_fit_rows])
            predicted = model.predict(x[fold_val_rows])
            fold_rmses.append(_weighted_rmse(y[fold_val_rows], predicted, weights[fold_val_rows]))
        cv_rmse = float(np.mean(fold_rmses))
        search_rows.append({"candidate": candidate, **params, "cv_rmse": cv_rmse})
        if best is None or cv_rmse < best["cv_rmse"]:
            best = {"candidate": candidate, "params": params, "cv_rmse": cv_rmse}
    return pd.DataFrame(search_rows), best


def run_tuning(processed: Path = PROCESSED, model_dir: Path = MODEL_DIR, results: Path = RESULTS,
               n_iter: int = 10, n_splits: int = 3, regularized: bool = False):
    """Tune HGB (GPG-007's best candidate) by weighted 3-fold CV inside fit_idx, then
    evaluate the winning config on the *same* fit/validation split as GPG-006/007 so
    results stay directly comparable. The reserved GPG-003 test file is never read."""
    x, y, weights, female, features, target = load_training_data(processed)
    fit_idx, val_idx = validation_split(female)
    param_distributions = HGB_PARAM_DISTRIBUTIONS_REGULARIZED if regularized else HGB_PARAM_DISTRIBUTIONS
    search_table, best = tune_hgb(x, y, weights, fit_idx, n_iter=n_iter, n_splits=n_splits,
                                   param_distributions=param_distributions)

    model_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    search_table.sort_values("cv_rmse").to_csv(results / "GPG-008_cv_search.csv", index=False)

    tuned = HistGradientBoostingRegressor(random_state=SEED, **best["params"])
    started = perf_counter()
    tuned.fit(x[fit_idx], y[fit_idx], sample_weight=weights[fit_idx])
    elapsed = perf_counter() - started
    train_scores = _metrics(y[fit_idx], tuned.predict(x[fit_idx]), weights[fit_idx])
    val_scores = _metrics(y[val_idx], tuned.predict(x[val_idx]), weights[val_idx])
    tuned_row = {
        "model": "hist_gradient_boosting_tuned", "fit_rows": len(fit_idx),
        "validation_rows": len(val_idx), "n_features": len(features), "fit_seconds": elapsed,
        **{f"train_{key}": value for key, value in train_scores.items()},
        **{f"validation_{key}": value for key, value in val_scores.items()},
    }
    joblib.dump({"model": tuned, "features": features, "target": target},
                model_dir / "gpg_hist_gradient_boosting_tuned.joblib")

    gpg_007_path = results / "GPG-007_model_metrics.csv"
    comparison_rows = [tuned_row]
    if gpg_007_path.is_file():
        comparison_rows = pd.read_csv(gpg_007_path).to_dict("records") + comparison_rows
    comparison = pd.DataFrame(comparison_rows)
    comparison["overfitting_gap_rmse"] = comparison["validation_rmse"] - comparison["train_rmse"]
    comparison.to_csv(results / "GPG-008_model_comparison.csv", index=False)

    manifest = {
        "source": "cps_model_train_fe.csv.gz", "target": target, "features": features,
        "random_state": SEED, "validation_fraction": 0.20, "stratified_by": "female",
        "weighted_fit_and_metrics": True, "fit_rows": len(fit_idx), "validation_rows": len(val_idx),
        "cv_splits_for_tuning": n_splits, "search_candidates": n_iter,
        "best_params": best["params"], "best_cv_rmse": best["cv_rmse"],
        "reserved_test_used": False,
    }
    (model_dir / "gpg_tuning_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return search_table, comparison


BEST_HGB_PARAMS = {
    "min_samples_leaf": 50, "max_leaf_nodes": 31, "max_iter": 200,
    "learning_rate": 0.08, "l2_regularization": 10.0,
}


def load_test_data(processed: Path, features: list[str], target: str, weight: str):
    """Read the sealed GPG-003 test matrix. Call only once, for the single final evaluation."""
    test_path = processed / "cps_model_test_fe.csv.gz"
    if not test_path.is_file():
        raise FileNotFoundError(f"Missing {test_path}. Run notebooks/GPG-003_preprocessing.ipynb first.")
    frame = pd.read_csv(test_path)
    missing = (set(features) | {target, weight}) - set(frame.columns)
    if missing:
        raise ValueError(f"GPG-003 test matrix is missing columns: {sorted(missing)}")
    x = frame[features].to_numpy(dtype=np.float32, copy=True)
    y = frame[target].to_numpy(dtype=np.float64)
    weights = frame[weight].to_numpy(dtype=np.float64)
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(weights).all()):
        raise ValueError("Test matrix, target and weights must contain only finite values.")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Test survey weights must be nonnegative with positive total weight.")
    return x, y, weights


def run_final_evaluation(processed: Path = PROCESSED, model_dir: Path = MODEL_DIR, results: Path = RESULTS,
                          params: dict | None = None):
    """Refit the selected model (regularized tuned HGB) on the full existing training
    matrix, then evaluate it ONCE on the sealed GPG-003 test file. Call this only after
    model selection is final; it is the single intended use of the test set."""
    params = params or BEST_HGB_PARAMS
    x_train, y_train, weights_train, _, features, target = load_training_data(processed)
    weight_col = json.loads((processed / "model_features_fe.json").read_text())["weight"]
    x_test, y_test, weights_test = load_test_data(processed, features, target, weight_col)

    model_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    final_model = HistGradientBoostingRegressor(random_state=SEED, **params)
    started = perf_counter()
    final_model.fit(x_train, y_train, sample_weight=weights_train)
    elapsed = perf_counter() - started
    train_scores = _metrics(y_train, final_model.predict(x_train), weights_train)
    test_scores = _metrics(y_test, final_model.predict(x_test), weights_test)

    row = {
        "model": "hist_gradient_boosting_final", "train_rows": len(y_train), "test_rows": len(y_test),
        "n_features": len(features), "fit_seconds": elapsed, "params": json.dumps(params),
        **{f"train_{key}": value for key, value in train_scores.items()},
        **{f"test_{key}": value for key, value in test_scores.items()},
    }
    table = pd.DataFrame([row])
    table.to_csv(results / "GPG-008_final_test_metrics.csv", index=False)
    joblib.dump({"model": final_model, "features": features, "target": target},
                model_dir / "gpg_final_model.joblib")

    manifest = {
        "source_train": "cps_model_train_fe.csv.gz", "source_test": "cps_model_test_fe.csv.gz",
        "target": target, "features": features, "random_state": SEED, "params": params,
        "train_rows": len(y_train), "test_rows": len(y_test), "reserved_test_used": True,
    }
    (model_dir / "gpg_final_model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return table


def run(mode: str = "models", processed: Path = PROCESSED,
        model_dir: Path = MODEL_DIR, results: Path = RESULTS):
    """Fit baseline or four fixed models; return comparable train/validation metrics."""
    if mode not in {"baseline", "models"}:
        raise ValueError("mode must be 'baseline' or 'models'")
    x, y, weights, female, features, target = load_training_data(processed)
    fit_idx, val_idx = validation_split(female)
    if weights[fit_idx].sum() <= 0 or weights[val_idx].sum() <= 0:
        raise ValueError("Both fit and validation splits need positive total survey weight.")
    models = model_catalog()
    if mode == "baseline":
        models = {"linear_regression": models["linear_regression"]}
    model_dir.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, model in models.items():
        started = perf_counter()
        model.fit(x[fit_idx], y[fit_idx], sample_weight=weights[fit_idx])
        elapsed = perf_counter() - started
        train_scores = _metrics(y[fit_idx], model.predict(x[fit_idx]), weights[fit_idx])
        val_scores = _metrics(y[val_idx], model.predict(x[val_idx]), weights[val_idx])
        rows.append({
            "model": name, "fit_rows": len(fit_idx), "validation_rows": len(val_idx),
            "n_features": len(features), "fit_seconds": elapsed,
            **{f"train_{key}": value for key, value in train_scores.items()},
            **{f"validation_{key}": value for key, value in val_scores.items()},
        })
        joblib.dump({"model": model, "features": features, "target": target},
                    model_dir / f"gpg_{name}.joblib")

    table = pd.DataFrame(rows)
    output_name = "GPG-006_baseline_metrics.csv" if mode == "baseline" else "GPG-007_model_metrics.csv"
    table.to_csv(results / output_name, index=False)
    manifest = {
        "source": "cps_model_train_fe.csv.gz", "target": target,
        "features": features, "random_state": SEED, "validation_fraction": 0.20,
        "stratified_by": "female", "weighted_fit_and_metrics": True,
        "fit_rows": len(fit_idx), "validation_rows": len(val_idx),
        "reserved_test_used": False,
    }
    (model_dir / "gpg_modeling_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "models", "tune", "final"))
    parser.add_argument("--n-iter", type=int, default=10, help="tune mode: search candidates")
    parser.add_argument("--n-splits", type=int, default=3, help="tune mode: CV folds inside fit_idx")
    parser.add_argument("--regularized", action="store_true",
                         help="tune mode: use the narrower, more-regularized HGB param space")
    args = parser.parse_args()
    if args.mode == "tune":
        search_table, comparison = run_tuning(n_iter=args.n_iter, n_splits=args.n_splits,
                                               regularized=args.regularized)
        print(search_table.sort_values("cv_rmse").to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print()
        print(comparison.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    elif args.mode == "final":
        print(run_final_evaluation().to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    else:
        print(run(args.mode).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
