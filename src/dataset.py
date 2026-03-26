"""
Gestion des données pour la prédiction de fin d'orage
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List

from preprocessing import FEATURE_COLS

FEATURES_PATH = Path(__file__).parent.parent / "features.parquet"
RANDOM_SEED = 42


def split_by_alert(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    id_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
    storm_ids = df[id_col].unique()
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(storm_ids)

    n = len(storm_ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_ids = set(storm_ids[:n_train])
    val_ids = set(storm_ids[n_train : n_train + n_val])
    test_ids = set(storm_ids[n_train + n_val :])

    train = df[df[id_col].isin(train_ids)].copy()
    val = df[df[id_col].isin(val_ids)].copy()
    test = df[df[id_col].isin(test_ids)].copy()

    print(
        f"Split : train={len(train_ids)} orages, "
        f"val={len(val_ids)} orages, "
        f"test={len(test_ids)} orages"
    )
    return train, val, test


def load_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_parquet(FEATURES_PATH)
    return split_by_alert(df)


def build_sequences(df: pd.DataFrame) -> List[Dict]:
    id_col = "storm_id" if "storm_id" in df.columns else "airport_alert_id"
    sequences = []
    for _, group in df.groupby(id_col):
        group = group.sort_values("time_since_alert_start")
        X = group[FEATURE_COLS].values.astype(np.float32)
        y = group["target"].values.astype(np.float32)
        sequences.append({"X": X, "y": y, "length": len(X)})
    return sequences


try:
    import torch
    from torch.utils.data import Dataset
    from torch.nn.utils.rnn import pad_sequence

    class StormSequenceDataset(Dataset):
        def __init__(self, sequences: List[Dict]):
            self.sequences = sequences

        def __len__(self):
            return len(self.sequences)

        def __getitem__(self, idx):
            s = self.sequences[idx]
            return (
                torch.tensor(s["X"], dtype=torch.float32),
                torch.tensor(s["y"], dtype=torch.float32),
                s["length"],
            )

    def collate_fn(batch):
        xs, ys, lengths = zip(*batch)
        xs_padded = pad_sequence(xs, batch_first=True)
        ys_padded = pad_sequence(ys, batch_first=True)
        lengths = torch.tensor(lengths, dtype=torch.long)
        return xs_padded, ys_padded, lengths

except ImportError:
    pass


if __name__ == "__main__":
    train, val, test = load_splits()
    print(f"Train : {len(train)} éclairs, {train['target'].mean()*100:.1f}% positifs")
    print(f"Val   : {len(val)} éclairs, {val['target'].mean()*100:.1f}% positifs")
    print(f"Test  : {len(test)} éclairs, {test['target'].mean()*100:.1f}% positifs")
