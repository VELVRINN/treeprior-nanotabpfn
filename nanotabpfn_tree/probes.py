"""Mechanistic attention & inductive-bias probe helpers for TreePrior-nanoTabPFN."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from .model import NanoTabPFNClassifier


def compute_attention_diagnostics(
    clf: NanoTabPFNClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    informative_cols: List[int] | None = None,
) -> Dict[str, float]:
    """Extract Layer 1-3 feature-attention entropy, datapoint-attention entropy, and noise-column leakage."""
    clf.fit(X_train, y_train)
    _, attn_layers = clf.predict_proba(X_test, return_attention=True, average_heads=False)

    out: Dict[str, float] = {}
    sep = X_train.shape[0]
    n_feat = X_train.shape[1]

    for layer_idx, (feat_w, dp_w) in enumerate(attn_layers, start=1):
        # feat_w: (1, N, H, F+1, F+1); dp_w: (1, F+1, H, N, sep)
        # Target-token feature attention on test rows -> (N_test, H, F+1)
        f_tgt = feat_w[0, sep:, :, -1, :].clamp(min=1e-9)
        f_ent = float((-(f_tgt * torch.log2(f_tgt)).sum(dim=-1)).mean().item())
        out[f"L{layer_idx}_feat_entropy_bits"] = round(f_ent, 4)

        # Target-column datapoint attention on test rows -> (H, N_test, sep)
        d_tgt = dp_w[0, -1, :, sep:, :].clamp(min=1e-9)
        d_ent = float((-(d_tgt * torch.log2(d_tgt)).sum(dim=-1)).mean().item())
        out[f"L{layer_idx}_dp_entropy_bits"] = round(d_ent, 4)
        out[f"L{layer_idx}_dp_top5_mass"] = round(
            float(torch.topk(d_tgt, k=min(5, sep), dim=-1).values.sum(dim=-1).mean().item()), 4
        )

        if informative_cols is not None:
            feat_only = feat_w[0, sep:, :, -1, :n_feat]  # (N_test, H, F)
            feat_only = feat_only / feat_only.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            info_mass = float(feat_only[:, :, informative_cols].sum(dim=-1).mean().item())
            out[f"L{layer_idx}_informative_feat_mass"] = round(info_mass, 4)

    return out
