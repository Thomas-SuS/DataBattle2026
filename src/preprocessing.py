"""
Feature engineering pour la prédiction de fin d'orage
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "data.csv"
OUTPUT_PATH = Path(__file__).parent.parent / "features.parquet"

ROLLING_WINDOWS = [3, 5, 10, 20]


def load_and_filter(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["airport_alert_id"].notna()].copy()
    df["target"] = df["is_last_lightning_cloud_ground"].astype(int)
    df["storm_id"] = (
        df["airport"].astype(str) + "_" + df["airport_alert_id"].astype(str)
    )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    if "storm_id" not in df.columns:
        df = df.copy()
        if "airport" in df.columns:
            df["storm_id"] = (
                df["airport"].astype(str) + "_" + df["airport_alert_id"].astype(str)
            )
        else:
            df["storm_id"] = df["airport_alert_id"].astype(str)

    df = df.sort_values(["storm_id", "date"]).reset_index(drop=True)

    results = []
    for alert_id, group in df.groupby("storm_id", sort=False):
        group = group.sort_values("date").copy()
        t = group["date"]

        group["strike_index"] = np.arange(len(group))
        group["n_strikes_so_far"] = np.arange(1, len(group) + 1)
        group["time_since_alert_start"] = (t - t.iloc[0]).dt.total_seconds()
        group["time_since_last_strike"] = t.diff().dt.total_seconds().fillna(0)
        group["delta_lat"] = group["lat"].diff().fillna(0)
        group["delta_lon"] = group["lon"].diff().fillna(0)
        group["hour_of_day"] = t.dt.hour
        group["day_of_week"] = t.dt.dayofweek
        group["month"] = t.dt.month

        for w in ROLLING_WINDOWS:
            for col, agg in [
                ("amplitude", "mean"),
                ("amplitude", "std"),
                ("dist", "mean"),
                ("maxis", "mean"),
                ("time_since_last_strike", "mean"),
            ]:
                group[f"roll{w}_{agg}_{col}"] = (
                    group[col].rolling(w, min_periods=1).agg(agg).fillna(0)
                )

        group["ema_interarrival"] = (
            group["time_since_last_strike"].ewm(span=5, adjust=False).mean()
        )

        def rolling_slope(s: pd.Series, w: int = 5) -> pd.Series:
            slopes = []
            arr = s.values
            for i in range(len(arr)):
                chunk = arr[max(0, i - w + 1) : i + 1]
                if len(chunk) < 2:
                    slopes.append(0.0)
                else:
                    x = np.arange(len(chunk), dtype=float)
                    slopes.append(np.polyfit(x, chunk, 1)[0])
            return pd.Series(slopes, index=s.index)

        group["amplitude_trend"] = rolling_slope(group["amplitude"])

        t_sec = group["time_since_alert_start"].values
        rates = []
        for i in range(len(t_sec)):
            window_mask = t_sec[: i + 1] >= (t_sec[i] - 300)
            rates.append(window_mask.sum() / 5.0)
        group["strike_rate_5min"] = rates

        results.append(group)

    return pd.concat(results, ignore_index=True)


def _rolling_feature_names() -> list[str]:
    names = []
    for w in ROLLING_WINDOWS:
        for col, agg in [
            ("amplitude", "mean"),
            ("amplitude", "std"),
            ("dist", "mean"),
            ("maxis", "mean"),
            ("time_since_last_strike", "mean"),
        ]:
            names.append(f"roll{w}_{agg}_{col}")
    return names


FEATURE_COLS = [
    "amplitude",
    "maxis",
    "dist",
    "azimuth",
    "lat",
    "lon",
    "strike_index",
    "n_strikes_so_far",
    "time_since_alert_start",
    "time_since_last_strike",
    "delta_lat",
    "delta_lon",
    "hour_of_day",
    "day_of_week",
    "month",
    "ema_interarrival",
    "amplitude_trend",
    "strike_rate_5min",
    *_rolling_feature_names(),
]


def main():
    print("Chargement et filtrage...")
    df = load_and_filter(DATA_PATH)
    print(f"  {len(df)} éclairs d'alerte, {df['airport_alert_id'].nunique()} alertes")

    print("Feature engineering...")
    df = engineer_features(df)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Features manquantes : {missing}")

    df.to_parquet(OUTPUT_PATH, index=False)
    print(f"Sauvegarde OK : {OUTPUT_PATH}")
    print(f"  Positifs : {df['target'].sum()} ({df['target'].mean()*100:.1f}%)")


if __name__ == "__main__":
    main()
