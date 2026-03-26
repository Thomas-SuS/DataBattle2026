"""
Evaluation des modèles de prédiction de fin d'orage
"""

import numpy as np
import pandas as pd
from typing import Dict

from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

MAX_ALERT_DURATION_S = 86_400


def optimal_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    best_f1, best_thresh = 0.0, 0.5
    for t in np.linspace(0.01, 0.99, 99):
        pred = (proba >= t).astype(int)
        f = f1_score(y_true, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_thresh = f, t
    return best_thresh


def mae_time_remaining(df: pd.DataFrame, proba: np.ndarray, threshold: float) -> float:
    """
    Erreur moyenne (minutes) entre le moment où le modèle prédit la fin d'alerte
    et la vraie fin. Si aucun strike n'est prédit positif, on pénalise avec
    la durée totale de l'alerte. Les alertes > 24h sont exclues.
    """
    df = df.copy()
    df["proba"] = proba
    df["predicted"] = (proba >= threshold).astype(int)

    group_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
    errors = []
    for _, group in df.groupby(group_col):
        group = group.sort_values("time_since_alert_start")
        t_end = group["time_since_alert_start"].iloc[-1]
        if t_end > MAX_ALERT_DURATION_S:
            continue

        predicted_pos = group[group["predicted"] == 1]
        t_detected = (
            predicted_pos["time_since_alert_start"].iloc[0]
            if len(predicted_pos) > 0
            else t_end
        )
        errors.append(abs(t_end - t_detected) / 60.0)

    return float(np.mean(errors)) if errors else float("nan")


def compute_metrics(
    y_true: np.ndarray, proba: np.ndarray, df: pd.DataFrame
) -> Dict[str, float]:
    thresh = optimal_threshold(y_true, proba)
    pred = (proba >= thresh).astype(int)
    mae = mae_time_remaining(df, proba, thresh) if df is not None else float("nan")

    return {
        "auc_roc": roc_auc_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "threshold": thresh,
        "mae_time_remaining_min": mae,
    }


def compare_models(results: Dict[str, Dict[str, float]]):
    df = pd.DataFrame(results).T
    print("\n── Comparaison des modèles ──")
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))
