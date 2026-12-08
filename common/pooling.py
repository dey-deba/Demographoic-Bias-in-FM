"""Slide-level aggregation of patch embeddings (thesis Section 2.3 / 3.5).

Each WSI is stored as a [N, D] tensor of patch embeddings. These functions turn
it into one [D] vector.
"""
import numpy as np
import torch
import torch.nn as nn


class MeanPooling(nn.Module):
    """Average over patches (thesis eq. 2.1)."""

    def forward(self, X: torch.Tensor) -> torch.Tensor:  # X: [B, N, D]
        return X.mean(dim=1)  # [B, D]


class AdaptiveMaxPooling(nn.Module):
    """Max over patches per feature dimension (thesis eq. 2.2).

    The original code used nn.AdaptiveMaxPool1d(K=8) over the patch axis and
    then took the max over the K bins. That is mathematically identical to a
    global max over all patches, so K has no effect. It is kept here as an
    argument only so the original computation can be reproduced exactly.
    """

    def __init__(self, K: int = 8):
        super().__init__()
        self.pool = nn.AdaptiveMaxPool1d(K)

    def forward(self, X: torch.Tensor) -> torch.Tensor:  # X: [B, N, D]
        x = self.pool(X.transpose(1, 2))   # [B, D, K]
        return x.max(dim=2).values         # [B, D]


class NoPooling(nn.Module):
    """For inputs that are already slide-level (PRISM slide_embedding, shape [D])."""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return X.reshape(X.shape[0], -1) if X.dim() > 1 else X.unsqueeze(0)


POOLINGS = {
    "mean": MeanPooling,
    "adaptmax": AdaptiveMaxPooling,
    "none": NoPooling,
}


def build_pooling(name: str) -> nn.Module:
    if name not in POOLINGS:
        raise ValueError(f"Unknown pooling '{name}'. Choose from {list(POOLINGS)}")
    return POOLINGS[name]().eval()


@torch.no_grad()
def pool_one_wsi(pool: nn.Module, X: torch.Tensor, device: torch.device) -> np.ndarray:
    """X: [N, D] patch embeddings (or [D] for slide-level inputs) -> [D] numpy."""
    if isinstance(pool, NoPooling):
        return X.float().reshape(-1).cpu().numpy()
    X = X.unsqueeze(0) if X.dim() == 2 else X   # [1, N, D]
    return pool(X.to(device)).squeeze(0).detach().cpu().numpy()
