"""
run_eval.py
Evalue un modèle pré-entraîné sur un CSV externe (même schéma que data.csv).

Usage:
    python src/run_eval.py --data segment_alerts_all_airports_eval.csv --model lstm
    python src/run_eval.py --data segment_alerts_all_airports_eval.csv --model gbr

Models:
    lstm -> models/lstm_uni.pt    (LSTM unidirectionnel)
    gbr  -> models/gbr.pkl        (GBR + KMeans)
"""

import argparse
import pickle
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import engineer_features, FEATURE_COLS
from evaluate import compute_metrics
from train_gbr import predict_proba_gbr

try:
    from train_dl import StandardScaler as _DL_Scaler
    import __main__

    __main__.StandardScaler = _DL_Scaler
except ImportError:
    pass


def load_eval_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["date"])
    df = df[df["airport_alert_id"].notna()].copy()
    df["target"] = df["is_last_lightning_cloud_ground"].astype(int)
    if "airport" in df.columns:
        df["storm_id"] = (
            df["airport"].astype(str) + "_" + df["airport_alert_id"].astype(str)
        )
    else:
        df["storm_id"] = df["airport_alert_id"].astype(str)
    n_storms = df["storm_id"].nunique()
    print(f"Eval set: {len(df)} strikes, {n_storms} orages uniques")
    print(f"  Positifs: {df['target'].sum()} ({df['target'].mean()*100:.1f}%)")
    print(f"  Periode: {df['date'].min().date()} -> {df['date'].max().date()}")
    return df


def get_features(df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(df)


def predict_lstm(df: pd.DataFrame) -> np.ndarray:
    import torch
    from train_dl import UniLSTM

    checkpoint = torch.load(ROOT / "models" / "lstm_uni.pt", map_location="cpu")
    with open(ROOT / "models" / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    if "hparams" in checkpoint:
        hp = checkpoint["hparams"]
        hidden_size = hp["hidden_size"]
        num_layers = hp["num_layers"]
        dropout = hp["dropout"]
        state_dict = checkpoint["state_dict"]
    else:
        hidden_size = checkpoint.get("hidden_size", 64)
        num_layers = checkpoint.get("num_layers", 2)
        dropout = checkpoint.get("dropout", 0.0)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))

    model = UniLSTM(
        input_size=len(FEATURE_COLS),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(state_dict)
    model.eval()

    id_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
    df_r = df.reset_index(drop=True)
    probas = np.zeros(len(df_r))
    idx = 0
    for _, group in df_r.groupby(id_col):
        group = group.sort_values("time_since_alert_start")
        X = scaler.transform(group[FEATURE_COLS].values).astype(np.float32)
        lengths = torch.tensor([len(X)])
        X_t = torch.tensor(X).unsqueeze(0)
        with torch.no_grad():
            logits = model(X_t, lengths).squeeze(0).numpy()
        p = 1.0 / (1.0 + np.exp(-logits))
        probas[idx : idx + len(group)] = p
        idx += len(group)
    return probas


def predict_gbr(df: pd.DataFrame) -> np.ndarray:
    with open(ROOT / "models" / "gbr.pkl", "rb") as f:
        models = pickle.load(f)
    return predict_proba_gbr(models, df)


PREDICTORS = {
    "lstm": predict_lstm,
    "gbr": predict_gbr,
}

MODEL_NAMES = {
    "lstm": "LSTM unidirectionnel",
    "gbr": "GBR + KMeans",
}


def main():
    parser = argparse.ArgumentParser(description="Evaluate a model on an external CSV.")
    parser.add_argument("--data", required=True, help="Path to eval CSV file")
    parser.add_argument(
        "--model",
        default="lstm",
        choices=list(PREDICTORS.keys()),
        help="Model to evaluate",
    )
    parser.add_argument(
        "--all", action="store_true", help="Evaluate all models and compare"
    )
    args = parser.parse_args()

    csv_path = Path(args.data)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path
    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        sys.exit(1)

    print(f"\nLoading eval data from {csv_path.name}...")
    raw_df = load_eval_data(csv_path)

    models_to_run = list(PREDICTORS.keys()) if args.all else [args.model]

    all_results = {}
    for model_type in models_to_run:
        print(f"\n=== {MODEL_NAMES[model_type]} ===")
        print("Feature engineering...")
        df = get_features(raw_df.copy())

        print("Prediction...")
        try:
            proba = PREDICTORS[model_type](df)
            metrics = compute_metrics(df["target"].values, proba, df)
            all_results[MODEL_NAMES[model_type]] = metrics
            print("Metrics:")
            for k, v in metrics.items():
                print(f"  {k}: {v:.4f}")
        except Exception as e:
            import traceback

            print(f"  FAILED: {e}")
            traceback.print_exc()

    if len(all_results) > 1:
        print("\n=== Comparaison ===")
        result_df = pd.DataFrame(all_results).T
        print(result_df.to_string(float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
