"""Reading a WSI embedding manifest and its .pt files."""
import numpy as np
import pandas as pd
import torch

from common.pooling import build_pooling, pool_one_wsi

REQUIRED_COLUMNS = ["embedding_path", "group_id", "case_code"]


def load_manifest(manifest_csv: str, label_col: str | None = None) -> pd.DataFrame:
    """Load a WSI-level embedding manifest (one row per slide).

    If label_col is given, rows with a missing label are dropped and an integer
    'label' column is added (same behaviour as the original WSIEmbeddingDataset).
    """
    df = pd.read_csv(manifest_csv, low_memory=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{manifest_csv} is missing required columns: {missing}")

    if label_col is not None:
        if label_col not in df.columns:
            raise ValueError(f"Label column '{label_col}' not found in {manifest_csv}")
        df = df[df[label_col].notna()].copy()
        df["label"] = df[label_col].astype(int)

    df["case_code"] = df["case_code"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_embedding(path: str, embed_key: str = "embeddings") -> torch.Tensor:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj[embed_key].float()


def pooled_matrix(df: pd.DataFrame, pooling: str, embed_key: str = "embeddings",
                  device: torch.device | None = None) -> np.ndarray:
    """Pool every slide in df once. Returns X [n_slides, D] aligned with df rows."""
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pool = build_pooling(pooling).to(device)
    return np.stack(
        [pool_one_wsi(pool, load_embedding(p, embed_key), device) for p in df["embedding_path"]],
        axis=0,
    )
