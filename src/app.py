"""
app.py
Interface web Flask pour tester les modeles de prediction de fin d'orage.
URL: http://localhost:5000
"""

import io
import sys
import pickle
import traceback
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

from flask import Flask, request, jsonify, render_template, after_this_request

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(Path(__file__).parent))

from preprocessing import engineer_features, FEATURE_COLS
from evaluate import compute_metrics, optimal_threshold
from train_gbr import predict_proba_gbr

app = Flask(__name__)


def _safe(v, ndigits=4):
    """Convertit NaN/inf en None pour JSON valide."""
    try:
        f = float(v)
        return None if (f != f or abs(f) == float("inf")) else round(f, ndigits)
    except Exception:
        return None


@app.after_request
def add_cors(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


@app.route("/api/<path:path>", methods=["OPTIONS"])
def options_handler(path):
    return "", 204


_manual_session: dict = {"strikes": [], "airport": "Ajaccio"}


def load_gbr():
    with open(ROOT / "models" / "gbr.pkl", "rb") as f:
        return pickle.load(f)


def load_lstm():
    import torch
    from train_dl import UniLSTM, StandardScaler as _SC
    import __main__

    __main__.StandardScaler = _SC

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
    return model, scaler


MODELS = {
    "lstm": {"label": "LSTM", "loader": load_lstm},
    "gbr": {"label": "GBR + KMeans", "loader": load_gbr},
}


def predict(model_key: str, df: pd.DataFrame) -> np.ndarray:
    if model_key == "lstm":
        import torch

        lstm_model, scaler = load_lstm()
        probas = np.zeros(len(df))
        id_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
        idx = 0
        for _, group in df.groupby(id_col):
            group = group.sort_values("time_since_alert_start")
            X = scaler.transform(group[FEATURE_COLS].values).astype(np.float32)
            lengths = torch.tensor([len(X)])
            X_t = torch.tensor(X).unsqueeze(0)
            with torch.no_grad():
                logits = lstm_model(X_t, lengths).squeeze(0).numpy()
            p = 1 / (1 + np.exp(-logits))
            probas[idx : idx + len(group)] = p
            idx += len(group)
        return probas

    if model_key == "gbr":
        models = load_gbr()
        return predict_proba_gbr(models, df)

    raise ValueError(f"Modele inconnu: {model_key}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/eval-dataset", methods=["POST"])
def eval_dataset():
    try:
        model_key = request.form.get("model", "lstm")
        file = request.files.get("file")
        if file is None:
            return jsonify({"error": "Fichier manquant"}), 400

        raw = pd.read_csv(
            io.StringIO(file.read().decode("utf-8")), parse_dates=["date"]
        )
        df = raw[raw["airport_alert_id"].notna()].copy()
        if len(df) == 0:
            return jsonify({"error": "Aucun eclair d'alerte dans ce fichier"}), 400

        df["target"] = df["is_last_lightning_cloud_ground"].astype(int)
        df = engineer_features(df)

        proba = predict(model_key, df)
        metrics = compute_metrics(df["target"].values, proba, df)
        thresh = metrics["threshold"]

        df["proba"] = proba
        df["predicted"] = (proba >= thresh).astype(int)
        per_airport = []
        for airport, grp in df.groupby("airport"):
            try:
                m = compute_metrics(grp["target"].values, grp["proba"].values, grp)
                per_airport.append(
                    {
                        "airport": airport,
                        "n_alerts": int(grp["airport_alert_id"].nunique()),
                        "n_strikes": len(grp),
                        "auc_roc": _safe(m["auc_roc"]),
                        "f1": _safe(m["f1"]),
                        "recall": _safe(m["recall"]),
                        "mae_min": _safe(m["mae_time_remaining_min"], 1),
                    }
                )
            except Exception as e:
                per_airport.append(
                    {
                        "airport": airport,
                        "n_alerts": int(grp["airport_alert_id"].nunique()),
                        "n_strikes": len(grp),
                        "auc_roc": None,
                        "f1": None,
                        "recall": None,
                        "mae_min": None,
                        "error": str(e),
                    }
                )

        return jsonify(
            {
                "model": MODELS[model_key]["label"],
                "n_alerts": int(df["airport_alert_id"].nunique()),
                "n_strikes": len(df),
                "period": f"{df['date'].min().date()} -> {df['date'].max().date()}",
                "metrics": {k: _safe(v) for k, v in metrics.items()},
                "per_airport": per_airport,
            }
        )

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/manual/reset", methods=["POST"])
def manual_reset():
    _manual_session["strikes"] = []
    data = request.get_json(silent=True) or {}
    _manual_session["airport"] = data.get("airport", "Ajaccio")
    return jsonify({"status": "ok", "message": "Session reinitialise"})


@app.route("/api/manual/add", methods=["POST"])
def manual_add():
    try:
        data = request.get_json()
        model_key = data.get("model", "lstm")

        strike = {
            "amplitude": float(data["amplitude"]),
            "maxis": float(data["maxis"]),
            "dist": float(data["dist"]),
            "azimuth": float(data["azimuth"]),
            "lat": float(data["lat"]),
            "lon": float(data["lon"]),
            "icloud": bool(data.get("icloud", False)),
            "date": data.get("date") or datetime.now(timezone.utc).isoformat(),
            "airport": _manual_session["airport"],
        }
        _manual_session["strikes"].append(strike)

        strikes = _manual_session["strikes"]
        df = pd.DataFrame(strikes)
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df["airport_alert_id"] = "manual_session"
        df["target"] = 0

        df = engineer_features(df)
        proba = predict(model_key, df)

        history = []
        for i, (s, p) in enumerate(zip(strikes, proba)):
            history.append(
                {
                    "index": i + 1,
                    "amplitude": s["amplitude"],
                    "dist": round(s["dist"], 2),
                    "azimuth": round(s["azimuth"], 1),
                    "date": s["date"],
                    "proba": round(float(p), 4),
                }
            )

        return jsonify(
            {
                "n_strikes": len(strikes),
                "latest_proba": round(float(proba[-1]), 4),
                "history": history,
            }
        )

    except Exception:
        return jsonify({"error": traceback.format_exc()}), 500


@app.route("/api/manual/history")
def manual_history():
    return jsonify(
        {
            "airport": _manual_session["airport"],
            "n_strikes": len(_manual_session["strikes"]),
            "strikes": _manual_session["strikes"],
        }
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
