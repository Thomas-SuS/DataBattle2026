"""
Gradient Boosting Regression + KMeans pour la prédiction de fin d'orage

On prédit le temps restant à chaque éclair, puis on convertit
cette estimation en probabilité de fin d'alerte. Le clustering KMeans
permet d'identifier des profils d'orages différents

Entrainement : python src/train_gbr.py
"""

import pickle
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from dataset import load_splits
from evaluate import compute_metrics

MODEL_PATH = Path(__file__).parent.parent / "models" / "gbr.pkl"

GBR_FEATURE_COLS = [
    "elapsed_min",  # temps écoulé depuis le début
    "strike_count",  # nombre d'éclairs depuis le début
    "accel",  # ratio taux récent / taux moyen (accélération)
    "dist_curr",  # distance du dernier éclair à l'aéroport
    "dist_trend",  # évolution de la distance depuis le début
    "spread",  # étendue spatiale (lat + lon)
    "icloud_rate",  # fraction d'éclairs intra-cloud
    "mean_amp",  # amplitude moyenne
    "hour",  # heure de début de l'orage
    "storm_type",  # cluster KMeans (0/1/2)
]


def _snapshot_at(group: pd.DataFrame, idx: int) -> dict:
    history = group.iloc[: idx + 1]
    elapsed_s = group["time_since_alert_start"].iloc[idx]
    elapsed_min = elapsed_s / 60.0 if elapsed_s > 0 else 0.1

    recent_mask = group["time_since_alert_start"].values[: idx + 1] >= (elapsed_s - 300)
    n_recent = int(recent_mask.sum())
    mean_rate = len(history) / max(elapsed_min / 5.0, 0.1)
    accel = n_recent / (mean_rate + 1.0)

    return {
        "elapsed_min": elapsed_min,
        "strike_count": len(history),
        "accel": accel,
        "dist_curr": history["dist"].iloc[-1],
        "dist_trend": float(history["dist"].iloc[-1] - history["dist"].iloc[0]),
        "spread": float(
            (history["lat"].max() - history["lat"].min())
            + (history["lon"].max() - history["lon"].min())
        ),
        "icloud_rate": float(history["icloud"].astype(float).mean()),
        "mean_amp": float(history["amplitude"].abs().mean()),
        "hour": int(group["date"].iloc[0].hour),
    }


def extract_all_snapshots(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values("time_since_alert_start").reset_index(drop=True)
    rows = [_snapshot_at(group, i) for i in range(len(group))]
    return pd.DataFrame(rows)


def build_training_data(df: pd.DataFrame) -> pd.DataFrame:
    group_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
    df = df.sort_values([group_col, "time_since_alert_start"])
    all_parts = []

    for alert_id, group in df.groupby(group_col, sort=False):
        group = group.sort_values("time_since_alert_start").reset_index(drop=True)
        total_s = group["time_since_alert_start"].iloc[-1]

        if total_s < 300 or total_s > 86_400:
            continue

        feats = extract_all_snapshots(group)
        total_min = total_s / 60.0
        elapsed_min = group["time_since_alert_start"].values / 60.0
        remaining_min = np.maximum(0.0, total_min - elapsed_min)

        feats["target_remaining_log"] = np.log1p(remaining_min)
        feats["target_binary"] = group["target"].values
        feats["storm_id"] = alert_id
        feats["airport_alert_id"] = group["airport_alert_id"].values
        feats["time_since_alert_start"] = group["time_since_alert_start"].values

        all_parts.append(feats)

    return pd.concat(all_parts, ignore_index=True)


def train(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    print("  Extraction des features (train)...")
    train_data = build_training_data(train_df)
    print(
        f"  {len(train_data)} lignes ({train_data['airport_alert_id'].nunique()} alertes)"
    )

    cluster_scaler = StandardScaler()
    X_clust = cluster_scaler.fit_transform(
        train_data[["strike_count", "spread", "mean_amp"]].values
    )
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    train_data["storm_type"] = kmeans.fit_predict(X_clust)
    print(f"  Clusters : {np.bincount(train_data['storm_type'])}")

    X_train = train_data[GBR_FEATURE_COLS].values
    y_train = train_data["target_remaining_log"].values

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model_mean = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=20,
            random_state=42,
        )
        model_mean.fit(X_train, y_train)

        model_q70 = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=0.70,
            max_iter=400,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=20,
            random_state=42,
        )
        model_q70.fit(X_train, y_train)

    return {
        "model_mean": model_mean,
        "model_q70": model_q70,
        "kmeans": kmeans,
        "cluster_scaler": cluster_scaler,
    }


def predict_proba_gbr(models: dict, df: pd.DataFrame) -> np.ndarray:
    """Convertit la prédiction de temps restant en probabilité : 1 / (1 + remaining_min)."""
    model_mean = models["model_mean"]
    kmeans = models["kmeans"]
    cluster_scaler = models["cluster_scaler"]

    df_r = df.reset_index(drop=True)
    probas = np.zeros(len(df_r))
    group_col = "storm_id" if "storm_id" in df_r.columns else "airport_alert_id"

    for alert_id, group in df_r.groupby(group_col, sort=False):
        group_sorted = group.sort_values("time_since_alert_start").reset_index(
            drop=True
        )
        feats = extract_all_snapshots(group_sorted)

        X_clust = cluster_scaler.transform(
            feats[["strike_count", "spread", "mean_amp"]].values
        )
        feats["storm_type"] = kmeans.predict(X_clust)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred_log = model_mean.predict(feats[GBR_FEATURE_COLS].values)

        remaining_min = np.expm1(np.maximum(0.0, pred_log))
        proba = 1.0 / (1.0 + remaining_min)

        orig_positions = (
            df_r[df_r[group_col] == alert_id]
            .sort_values("time_since_alert_start")
            .index.tolist()
        )
        for pos, p in zip(orig_positions, proba):
            probas[pos] = p

    return probas


def main():
    train_df, val_df, test_df = load_splits()

    print("Entraînement GBR + KMeans...")
    models = train(train_df, val_df)

    print("\nEvaluation sur val :")
    val_proba = predict_proba_gbr(models, val_df)
    for k, v in compute_metrics(val_df["target"].values, val_proba, val_df).items():
        print(f"  {k}: {v:.4f}")

    print("\nEvaluation sur test :")
    test_proba = predict_proba_gbr(models, test_df)
    for k, v in compute_metrics(test_df["target"].values, test_proba, test_df).items():
        print(f"  {k}: {v:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(models, f)
    print(f"\nModele sauvegarde : {MODEL_PATH}")


if __name__ == "__main__":
    main()
