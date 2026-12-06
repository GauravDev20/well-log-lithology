"""Blind-well Leave-One-Well-Out training, depth smoothing, and artifact export."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.utils.class_weight import compute_sample_weight

from src.data_loader import ADJACENT_FACIES


def smooth_well_probabilities(
    proba_matrix: np.ndarray,
    well_names: pd.Series,
    window: int = 5,
) -> np.ndarray:
    """Apply centered rolling mean to class probabilities within each well."""
    if window <= 1:
        return proba_matrix.argmax(axis=1) + 1

    prob_df = pd.DataFrame(proba_matrix)
    prob_df["Well Name"] = well_names.values
    smoothed = prob_df.groupby("Well Name", sort=False).transform(
        lambda s: s.rolling(window=window, center=True, min_periods=1).mean()
    )
    return smoothed.to_numpy().argmax(axis=1) + 1


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute exact accuracy, adjacent-facies accuracy, weighted F1, and macro F1."""
    adj = float(np.mean([p in ADJACENT_FACIES[t] for t, p in zip(y_true, y_pred)]))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "adjacent_accuracy": adj,
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def _build_xgb_classifier():
    """Create the standardized XGBoost classifier used in CV and final training."""
    from xgboost import XGBClassifier

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
    )


def run_leave_one_well_out(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    smooth_window: int = 5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate XGBoost with sqrt class weights under Leave-One-Well-Out CV."""
    X = df_feat[feature_cols]
    y = df_feat["Facies"] - 1
    groups = df_feat["Well Name"]

    oof_proba = np.zeros((len(df_feat), 9), dtype=float)
    for tr_idx, va_idx in LeaveOneGroupOut().split(X, y, groups):
        y_tr = y.iloc[tr_idx]
        sw = np.sqrt(compute_sample_weight("balanced", y_tr))

        model = _build_xgb_classifier()
        model.fit(X.iloc[tr_idx], y_tr, sample_weight=sw)
        oof_proba[va_idx] = model.predict_proba(X.iloc[va_idx])

    oof_pred = smooth_well_probabilities(oof_proba, groups, window=smooth_window)
    metrics = evaluate_predictions(df_feat["Facies"], oof_pred)
    return oof_pred, metrics


def train_and_save_final_model(
    df_feat: pd.DataFrame,
    feature_cols: list[str],
    oof_pred: np.ndarray,
    output_dir: Path,
) -> None:
    """Fit final XGBoost model on all real wells and export artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_full = df_feat["Facies"] - 1
    sw_full = np.sqrt(compute_sample_weight("balanced", y_full))

    final_model = _build_xgb_classifier()
    final_model.fit(df_feat[feature_cols], y_full, sample_weight=sw_full)

    final_model.save_model(str(output_dir / "well_log_facies_xgb.json"))
    joblib.dump(feature_cols, output_dir / "model_features.joblib")

    preds_df = df_feat[["Well Name", "Depth", "Formation", "Facies"]].copy()
    preds_df["Pred_XGB_Smooth"] = oof_pred
    preds_df.to_csv(output_dir / "blind_well_predictions.csv", index=False)
