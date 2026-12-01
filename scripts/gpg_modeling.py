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
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODEL_DIR = PROCESSED / "models"
RESULTS = ROOT / "docs" / "results"
SEED = 42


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
    parser.add_argument("mode", choices=("baseline", "models"))
    args = parser.parse_args()
    print(run(args.mode).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
