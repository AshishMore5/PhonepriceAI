"""Machine learning engine for PhonePrice AI.

Implements two independent Linear Regression solvers on the same dataset,
train/test split, and squared-error objective:
1. Closed-form Normal Equation via numerically stable least squares (np.linalg.lstsq).
2. Manual Batch Gradient Descent with feature standardization and unit back-conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS: Tuple[str, ...] = ("age_months", "storage_gb", "sale_price_inr")
FEATURE_COLUMNS: Tuple[str, ...] = ("age_months", "storage_gb")
TARGET_COLUMN: str = "sale_price_inr"
RANDOM_SEED: int = 42


class ModelTrainingError(Exception):
    """Raised when dataset loading, validation, or model training fails."""


@dataclass(frozen=True)
class ModelResult:
    """Trained linear regression parameters and test-set evaluation metrics."""

    name: str
    intercept: float
    age_coef: float
    storage_coef: float
    train_mse: float
    test_mae: float
    test_rmse: float
    test_r2: float
    y_test_pred: np.ndarray
    y_all_pred: np.ndarray
    loss_history: List[float] | None = None
    learning_rate: float | None = None
    n_iterations: int | None = None

    def predict(self, age_months: float, storage_gb: float) -> float:
        """Predict resale price in INR for a given age (months) and storage (GB)."""
        return float(
            self.intercept
            + self.age_coef * float(age_months)
            + self.storage_coef * float(storage_gb)
        )


@dataclass(frozen=True)
class TrainingPipelineOutput:
    """Complete bundle of dataset, split arrays, and both trained models."""

    df: pd.DataFrame
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    normal_eq: ModelResult
    gradient_descent: ModelResult
    best_model_name: str
    best_test_rmse: float
    avg_predicted_price: float


def validate_user_inputs(age_months: float, storage_gb: float) -> Tuple[float, float]:
    """Validate user-supplied smartphone specifications before prediction."""
    try:
        age = float(age_months)
        storage = float(storage_gb)
    except (TypeError, ValueError) as exc:
        raise ValueError("Age and storage must be valid numeric values.") from exc

    if not np.isfinite(age) or not np.isfinite(storage):
        raise ValueError("Age and storage must be finite numbers (not NaN or Inf).")
    if age < 0 or age > 120:
        raise ValueError("Phone age must be between 0 and 120 months.")
    if storage <= 0:
        raise ValueError("Storage capacity must be a positive number in GB.")
    return age, storage


def load_and_validate_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the smartphone CSV dataset and enforce schema and data quality checks."""
    path = Path(csv_path)
    if not path.exists():
        raise ModelTrainingError(f"Dataset file not found at: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ModelTrainingError(f"Failed to read CSV dataset: {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ModelTrainingError(
            f"Dataset is missing required columns: {', '.join(missing_cols)}"
        )

    df = df.copy()
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ModelTrainingError(
            "Dataset contains missing or non-numeric values in required columns."
        )

    if not np.isfinite(df[list(REQUIRED_COLUMNS)].to_numpy(dtype=np.float64)).all():
        raise ModelTrainingError("Dataset contains infinite values.")

    if len(df) < 10:
        raise ModelTrainingError(
            "Dataset must contain at least 10 records for reliable train/test evaluation."
        )

    if (df["age_months"] < 0).any() or (df["storage_gb"] <= 0).any() or (df["sale_price_inr"] <= 0).any():
        raise ModelTrainingError(
            "Dataset values must have non-negative age and positive storage/price."
        )

    return df


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    """Compute MAE, RMSE, and R^2 using scikit-learn metrics."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def fit_normal_equation(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_all: np.ndarray,
) -> ModelResult:
    """Fit Linear Regression via the closed-form Normal Equation (least squares).

    Mathematically solves W = (X^T X)^(-1) X^T y, implemented using
    numpy.linalg.lstsq (SVD/QR-based least squares) for numerical stability
    when features are correlated or nearly collinear.
    """
    # Prepend a column of ones to learn the intercept term w0 alongside feature weights.
    X_train_b = np.column_stack([np.ones(len(X_train), dtype=np.float64), X_train])
    X_test_b = np.column_stack([np.ones(len(X_test), dtype=np.float64), X_test])
    X_all_b = np.column_stack([np.ones(len(X_all), dtype=np.float64), X_all])

    # Check matrix rank to catch degenerate/singular feature matrices cleanly.
    rank = int(np.linalg.matrix_rank(X_train_b))
    if rank < X_train_b.shape[1]:
        raise ModelTrainingError(
            "Feature matrix is rank-deficient (singular). Cannot uniquely solve Normal Equation."
        )

    try:
        weights, _, _, _ = np.linalg.lstsq(X_train_b, y_train, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ModelTrainingError(f"Normal Equation solver failed: {exc}") from exc

    if not np.isfinite(weights).all():
        raise ModelTrainingError("Normal Equation produced non-finite weights.")

    y_train_pred = X_train_b @ weights
    y_test_pred = X_test_b @ weights
    y_all_pred = X_all_b @ weights

    train_mse = float(mean_squared_error(y_train, y_train_pred))
    mae, rmse, r2 = _compute_metrics(y_test, y_test_pred)

    return ModelResult(
        name="Normal Equation",
        intercept=float(weights[0]),
        age_coef=float(weights[1]),
        storage_coef=float(weights[2]),
        train_mse=train_mse,
        test_mae=mae,
        test_rmse=rmse,
        test_r2=r2,
        y_test_pred=y_test_pred,
        y_all_pred=y_all_pred,
    )


def fit_gradient_descent(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    X_all: np.ndarray,
    learning_rate: float = 0.05,
    n_iterations: int = 2000,
) -> ModelResult:
    """Fit Linear Regression manually using Batch Gradient Descent on MSE.

    Steps:
    1. Standardize training features (mean=0, std=1) so gradient steps remain well-conditioned
       across features of different scales (months vs GB).
    2. Initialize bias and feature weights to zero.
    3. Iteratively compute predictions, MSE loss, and exact MSE gradients, then update weights.
    4. Convert standardized weights back to original units (INR/month and INR/GB) for fair
       side-by-side comparison with the Normal Equation.
    """
    if learning_rate <= 0 or n_iterations <= 0:
        raise ModelTrainingError("Learning rate and iterations must be positive.")

    n_samples, n_features = X_train.shape

    # Compute standardization statistics strictly on training data to prevent leakage.
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    if np.any(feature_std == 0) or not np.isfinite(feature_std).all():
        raise ModelTrainingError(
            "One or more features have zero variance in the training split; cannot standardize."
        )

    X_train_scaled = (X_train - feature_mean) / feature_std

    # Initialize parameters in standardized space.
    weights_std = np.zeros(n_features, dtype=np.float64)
    bias_std = 0.0
    loss_history: List[float] = []

    for iteration in range(n_iterations):
        # Forward pass: linear predictions in standardized feature space.
        y_pred_train = X_train_scaled @ weights_std + bias_std
        errors = y_pred_train - y_train

        # Mean Squared Error objective: (1/N) * sum((y_hat - y)^2)
        mse = float(np.mean(errors ** 2))
        if not np.isfinite(mse):
            raise ModelTrainingError(
                f"Gradient Descent diverged at iteration {iteration + 1}. Try a smaller learning rate."
            )
        loss_history.append(mse)

        # Analytical gradients of MSE with respect to standardized weights and bias.
        grad_weights = (2.0 / n_samples) * (X_train_scaled.T @ errors)
        grad_bias = float((2.0 / n_samples) * np.sum(errors))

        # Parameter update step.
        weights_std = weights_std - learning_rate * grad_weights
        bias_std = bias_std - learning_rate * grad_bias

    # Convert standardized coefficients back into original feature units:
    # y = bias_std + sum(w_std_j * (x_j - mean_j) / std_j)
    #   = (bias_std - sum(w_std_j * mean_j / std_j)) + sum((w_std_j / std_j) * x_j)
    weights_orig = weights_std / feature_std
    intercept_orig = float(bias_std - np.sum(weights_orig * feature_mean))

    if not np.isfinite(weights_orig).all() or not np.isfinite(intercept_orig):
        raise ModelTrainingError("Gradient Descent produced non-finite coefficients.")

    y_train_pred = X_train @ weights_orig + intercept_orig
    y_test_pred = X_test @ weights_orig + intercept_orig
    y_all_pred = X_all @ weights_orig + intercept_orig

    train_mse = float(mean_squared_error(y_train, y_train_pred))
    mae, rmse, r2 = _compute_metrics(y_test, y_test_pred)

    return ModelResult(
        name="Gradient Descent",
        intercept=intercept_orig,
        age_coef=float(weights_orig[0]),
        storage_coef=float(weights_orig[1]),
        train_mse=train_mse,
        test_mae=mae,
        test_rmse=rmse,
        test_r2=r2,
        y_test_pred=y_test_pred,
        y_all_pred=y_all_pred,
        loss_history=loss_history,
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )


def train_and_evaluate(
    csv_path: str | Path,
    test_size: float = 0.2,
    random_state: int = RANDOM_SEED,
    learning_rate: float = 0.05,
    n_iterations: int = 2000,
) -> TrainingPipelineOutput:
    """Run the end-to-end training and fair evaluation pipeline for both algorithms."""
    df = load_and_validate_dataset(csv_path)

    X_all = df[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_all = df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    # Identical train/test split for both models using a fixed random seed.
    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=test_size,
        random_state=random_state,
    )

    normal_eq = fit_normal_equation(X_train, y_train, X_test, y_test, X_all)
    gradient_descent = fit_gradient_descent(
        X_train,
        y_train,
        X_test,
        y_test,
        X_all,
        learning_rate=learning_rate,
        n_iterations=n_iterations,
    )

    if normal_eq.test_rmse <= gradient_descent.test_rmse:
        best_model_name = normal_eq.name
        best_test_rmse = normal_eq.test_rmse
    else:
        best_model_name = gradient_descent.name
        best_test_rmse = gradient_descent.test_rmse

    # Average predicted price across the full dataset (mean of both models' dataset predictions).
    avg_predicted_price = float(
        0.5 * (np.mean(normal_eq.y_all_pred) + np.mean(gradient_descent.y_all_pred))
    )

    return TrainingPipelineOutput(
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        normal_eq=normal_eq,
        gradient_descent=gradient_descent,
        best_model_name=best_model_name,
        best_test_rmse=best_test_rmse,
        avg_predicted_price=avg_predicted_price,
    )


def summarize_prediction_agreement(
    pred_ne: float,
    pred_gd: float,
    tolerance_inr: float = 1.0,
) -> Dict[str, object]:
    """Compare predictions from both solvers and explain their agreement."""
    diff_inr = abs(pred_ne - pred_gd)
    avg_pred = 0.5 * (pred_ne + pred_gd)
    rel_diff_pct = (diff_inr / abs(avg_pred) * 100.0) if abs(avg_pred) > 1e-9 else 0.0
    is_close = diff_inr <= tolerance_inr

    if is_close:
        explanation = (
            f"The two predictions differ by only ₹{diff_inr:,.2f} ({rel_diff_pct:.4f}%), "
            "confirming that Batch Gradient Descent converged to the same global least-squares "
            "optimum as the closed-form Normal Equation."
        )
    else:
        explanation = (
            f"The two predictions differ by ₹{diff_inr:,.2f} ({rel_diff_pct:.3f}%). "
            "Small discrepancies occur when iterative Gradient Descent has not yet reached "
            "full machine-precision convergence for the chosen learning rate and iteration count."
        )

    return {
        "diff_inr": diff_inr,
        "rel_diff_pct": rel_diff_pct,
        "final_estimate": avg_pred,
        "is_close": is_close,
        "explanation": explanation,
    }
