"""
LSTM unidirectionnel pour la prédiction de fin d'orage en temps réel.
À chaque éclair, seul l'historique passé est utilisé (pas de fuite).
Optimisation des hyperparamètres via Optuna.

Entrainement : python src/train_dl.py
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

from dataset import load_splits, build_sequences, StormSequenceDataset, collate_fn
from preprocessing import FEATURE_COLS
from evaluate import compute_metrics

MODEL_PATH = Path(__file__).parent.parent / "models" / "lstm_uni.pt"
SCALER_PATH = Path(__file__).parent.parent / "models" / "scaler.pkl"

MAX_EPOCHS = 60
PATIENCE = 10
N_TRIALS = 20
GRAD_CLIP = 1.0


class UniLSTM(nn.Module):
    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        return self.head(out).squeeze(-1)


class StandardScaler:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def scale_sequences(sequences, scaler: StandardScaler, fit: bool = False) -> list:
    all_X = np.concatenate([s["X"] for s in sequences], axis=0)
    if fit:
        scaler.fit(all_X)
    scaled = []
    for s in sequences:
        s2 = dict(s)
        s2["X"] = scaler.transform(s["X"])
        scaled.append(s2)
    return scaled


def get_pos_weight(sequences) -> float:
    n_pos = sum(s["y"].sum() for s in sequences)
    n_neg = sum((s["y"] == 0).sum() for s in sequences)
    return n_neg / n_pos


def evaluate_model(
    model, loader, criterion, device
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_proba, all_targets = [], []
    with torch.no_grad():
        for X, y, lengths in loader:
            X, y, lengths = X.to(device), y.to(device), lengths.to(device)
            logits = model(X, lengths)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, l in enumerate(lengths):
                mask[i, :l] = True
            loss = criterion(logits[mask], y[mask])
            total_loss += loss.item() * mask.sum().item()
            all_proba.append(torch.sigmoid(logits)[mask].cpu().numpy())
            all_targets.append(y[mask].cpu().numpy())
    all_proba = np.concatenate(all_proba)
    all_targets = np.concatenate(all_targets)
    return total_loss / len(all_targets), all_proba, all_targets


def run_training(
    train_seq,
    val_seq,
    val_df,
    device,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    lr: float,
    batch_size: int,
    pos_weight: float,
) -> tuple[float, dict]:
    train_loader = DataLoader(
        StormSequenceDataset(train_seq),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        StormSequenceDataset(val_seq),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model = UniLSTM(
        input_size=len(FEATURE_COLS),
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_val_loss = float("inf")
    best_auc = 0.0
    best_state = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for X, y, lengths in train_loader:
            X, y, lengths = X.to(device), y.to(device), lengths.to(device)
            optimizer.zero_grad()
            logits = model(X, lengths)
            mask = torch.zeros_like(logits, dtype=torch.bool)
            for i, l in enumerate(lengths):
                mask[i, :l] = True
            loss = criterion(logits[mask], y[mask])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        val_loss, val_proba, val_targets = evaluate_model(
            model, val_loader, criterion, device
        )
        scheduler.step(val_loss)
        metrics = compute_metrics(val_targets, val_proba, val_df)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_auc = metrics["auc_roc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    return best_auc, best_state


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    train_df, val_df, test_df = load_splits()

    train_seq = build_sequences(train_df)
    val_seq = build_sequences(val_df)
    test_seq = build_sequences(test_df)

    scaler = StandardScaler()
    train_seq = scale_sequences(train_seq, scaler, fit=True)
    val_seq = scale_sequences(val_seq, scaler)
    test_seq = scale_sequences(test_seq, scaler)

    pos_weight = get_pos_weight(train_seq)
    print(f"pos_weight = {pos_weight:.1f}")

    def objective(trial: optuna.Trial) -> float:
        hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 256])
        num_layers = trial.suggest_int("num_layers", 1, 3)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        auc, _ = run_training(
            train_seq,
            val_seq,
            val_df,
            device,
            hidden_size,
            num_layers,
            dropout,
            lr,
            batch_size,
            pos_weight,
        )
        return auc

    print(f"\nOptuna HPO ({N_TRIALS} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS)

    bp = study.best_params
    print(f"Meilleurs hyperparametres : {bp}")
    print(f"Meilleur AUC val : {study.best_value:.4f}")

    print("\nEntrainement final...")
    best_auc, best_state = run_training(
        train_seq,
        val_seq,
        val_df,
        device,
        bp["hidden_size"],
        bp["num_layers"],
        bp["dropout"],
        bp["lr"],
        bp["batch_size"],
        pos_weight,
    )

    test_loader = DataLoader(
        StormSequenceDataset(test_seq),
        batch_size=bp["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )
    model = UniLSTM(
        input_size=len(FEATURE_COLS),
        hidden_size=bp["hidden_size"],
        num_layers=bp["num_layers"],
        dropout=bp["dropout"],
    ).to(device)
    model.load_state_dict(best_state)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

    print("\nEvaluation sur le test set :")
    _, test_proba, test_targets = evaluate_model(model, test_loader, criterion, device)
    for k, v in compute_metrics(test_targets, test_proba, test_df).items():
        print(f"  {k}: {v:.4f}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(
        {"state_dict": best_state, "input_size": len(FEATURE_COLS), "hparams": bp},
        MODEL_PATH,
    )
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"\nModele sauvegarde : {MODEL_PATH}")


if __name__ == "__main__":
    main()
