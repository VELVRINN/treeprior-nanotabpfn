"""Exact 356,066-parameter automl/nanoTabPFN backbone (arXiv:2511.03634, Apache-2.0).

Implements the two-way alternating attention tabular transformer:
- FeatureEncoder: train-only standardization (mean/std on :sep), clip(-100, 100), Linear(1, 96)
- TargetEncoder: pad test target slots with per-table y_train mean, Linear(1, 96)
- 3 x TransformerEncoderLayer (Post-Norm LayerNorm):
    1) self_attention_between_features  ((B*N, F+1, 96))
    2) self_attention_between_datapoints ((B*(F+1), N, 96), K/V strictly restricted to :sep)
    3) cell-wise MLP (96 -> 192 -> 96, GELU)
- Decoder: 96 -> 192 -> 2 on test target tokens (x[:, sep:, -1, :])

Includes an inference-only `return_attention=True` flag that returns Layer 1-3
`(feature_attn, datapoint_attn)` tensors with zero extra parameters and zero training overhead.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXACT_NANO_TABPFN_PARAMS = 356_066


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FeatureEncoder(nn.Module):
    """Train-only standardized scalar feature encoder preserving exact permutation invariance."""

    def __init__(self, embedding_size: int = 96) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    def forward(self, x: torch.Tensor, single_eval_pos: int) -> torch.Tensor:
        # x: (B, N, F)
        x_train = x[:, :single_eval_pos, :]
        mean = x_train.mean(dim=1, keepdim=True)
        if single_eval_pos > 1:
            std = x_train.std(dim=1, keepdim=True, unbiased=True)
        else:
            std = torch.zeros_like(mean)
        std = torch.nan_to_num(std, nan=0.0, posinf=0.0, neginf=0.0)
        x_norm = (x - mean) / (std + 1e-8)
        x_norm = torch.nan_to_num(x_norm, nan=0.0, posinf=100.0, neginf=-100.0)
        x_norm = torch.clip(x_norm, -100.0, 100.0)
        return self.linear_layer(x_norm.unsqueeze(-1))  # (B, N, F, E)


class TargetEncoder(nn.Module):
    """Scalar target encoder padding test slots with per-table y_train mean."""

    def __init__(self, embedding_size: int = 96) -> None:
        super().__init__()
        self.linear_layer = nn.Linear(1, embedding_size)

    def forward(self, y_train: torch.Tensor, num_rows: int) -> torch.Tensor:
        # y_train: (B, sep) or (B, sep, 1)
        if y_train.ndim == 3:
            y_train = y_train.squeeze(-1)
        y_train = y_train.to(dtype=self.linear_layer.weight.dtype)
        mean = y_train.mean(dim=1, keepdim=True)
        pad_len = num_rows - y_train.shape[1]
        if pad_len > 0:
            padding = mean.expand(-1, pad_len)
            y_full = torch.cat([y_train, padding], dim=1)
        else:
            y_full = y_train[:, :num_rows]
        return self.linear_layer(y_full.unsqueeze(-1)).unsqueeze(2)  # (B, N, 1, E)


class TransformerEncoderLayer(nn.Module):
    """Post-Norm alternating feature/datapoint attention block matching automl/nanoTabPFN."""

    def __init__(
        self,
        embedding_size: int = 96,
        nhead: int = 4,
        mlp_hidden_size: int = 192,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.nhead = nhead
        self.self_attention_between_datapoints = nn.MultiheadAttention(
            embed_dim=embedding_size,
            num_heads=nhead,
            batch_first=True,
        )
        self.self_attention_between_features = nn.MultiheadAttention(
            embed_dim=embedding_size,
            num_heads=nhead,
            batch_first=True,
        )
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, embedding_size)
        self.norm1 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)
        self.norm3 = nn.LayerNorm(embedding_size, eps=layer_norm_eps)

    def forward(
        self,
        src: torch.Tensor,
        single_eval_pos: int,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        # src: (B, N, C, E) where C = F + 1
        batch_size, num_rows, num_cols, emb_dim = src.shape

        # 1. Attention across features within each row (zero cross-row mixing)
        src_feat = src.reshape(batch_size * num_rows, num_cols, emb_dim)
        attn_feat, feat_weights = self.self_attention_between_features(
            src_feat,
            src_feat,
            src_feat,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        src = self.norm1(src + attn_feat.reshape(batch_size, num_rows, num_cols, emb_dim))

        # 2. Asymmetric attention across datapoints: K/V strictly restricted to [:single_eval_pos]
        # Splitting train and test queries guarantees exact bit-level isolation between test rows.
        src_dp = src.transpose(1, 2).reshape(batch_size * num_cols, num_rows, emb_dim)
        kv_train = src_dp[:, :single_eval_pos, :]
        q_train = kv_train
        q_test = src_dp[:, single_eval_pos:, :]

        attn_train, dp_weights_train = self.self_attention_between_datapoints(
            q_train,
            kv_train,
            kv_train,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        if q_test.shape[1] > 0:
            attn_test, dp_weights_test = self.self_attention_between_datapoints(
                q_test,
                kv_train,
                kv_train,
                need_weights=return_attention,
                average_attn_weights=False,
            )
            attn_dp = torch.cat([attn_train, attn_test], dim=1)
        else:
            attn_dp = attn_train
            dp_weights_test = None

        src = self.norm2(src + attn_dp.reshape(batch_size, num_cols, num_rows, emb_dim).transpose(1, 2))

        # 3. Cell-wise MLP (GELU)
        mlp_out = self.linear2(F.gelu(self.linear1(src)))
        src = self.norm3(src + mlp_out)

        if return_attention:
            feat_w = feat_weights.reshape(batch_size, num_rows, self.nhead, num_cols, num_cols)
            if dp_weights_test is not None:
                dp_w_full = torch.cat([dp_weights_train, dp_weights_test], dim=2)
            else:
                dp_w_full = dp_weights_train
            dp_w = dp_w_full.reshape(batch_size, num_cols, self.nhead, num_rows, single_eval_pos)
            return src, (feat_w, dp_w)
        return src


class Decoder(nn.Module):
    """MLP decoder mapping test target embeddings (96) -> class logits (num_outputs)."""

    def __init__(
        self,
        embedding_size: int = 96,
        mlp_hidden_size: int = 192,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        self.linear1 = nn.Linear(embedding_size, mlp_hidden_size)
        self.linear2 = nn.Linear(mlp_hidden_size, num_outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.gelu(self.linear1(x)))


class NanoTabPFNModel(nn.Module):
    """Exact 356,066-parameter nanoTabPFN backbone (arXiv:2511.03634, Apache-2.0)."""

    def __init__(
        self,
        embedding_size: int = 96,
        num_attention_heads: int = 4,
        mlp_hidden_size: int = 192,
        num_layers: int = 3,
        num_outputs: int = 2,
    ) -> None:
        super().__init__()
        self.embedding_size = embedding_size
        self.num_attention_heads = num_attention_heads
        self.mlp_hidden_size = mlp_hidden_size
        self.num_layers = num_layers
        self.num_outputs = num_outputs

        self.feature_encoder = FeatureEncoder(embedding_size)
        self.target_encoder = TargetEncoder(embedding_size)
        self.transformer_encoder = nn.ModuleList(
            [
                TransformerEncoderLayer(
                    embedding_size=embedding_size,
                    nhead=num_attention_heads,
                    mlp_hidden_size=mlp_hidden_size,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = Decoder(
            embedding_size=embedding_size,
            mlp_hidden_size=mlp_hidden_size,
            num_outputs=num_outputs,
        )

    def forward(
        self,
        src: Tuple[torch.Tensor, torch.Tensor],
        single_eval_pos: int,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, list[Tuple[torch.Tensor, torch.Tensor]]]]:
        x_src, y_train = src
        if x_src.ndim != 3:
            raise ValueError(f"Expected x_src of shape (B, N, F), got {tuple(x_src.shape)}")
        if not (1 <= single_eval_pos < x_src.shape[1]):
            raise ValueError(
                f"Expected 1 <= single_eval_pos < N ({x_src.shape[1]}), got {single_eval_pos}"
            )

        x_emb = self.feature_encoder(x_src, single_eval_pos)  # (B, N, F, E)
        y_emb = self.target_encoder(y_train, x_src.shape[1])  # (B, N, 1, E)
        h = torch.cat([x_emb, y_emb], dim=2)  # (B, N, F+1, E)

        attn_layers: list[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.transformer_encoder:
            if return_attention:
                h, attn_pair = layer(h, single_eval_pos, return_attention=True)
                attn_layers.append(attn_pair)
            else:
                h = layer(h, single_eval_pos, return_attention=False)

        test_target_repr = h[:, single_eval_pos:, -1, :]  # (B, N_test, E)
        logits = self.decoder(test_target_repr)  # (B, N_test, num_outputs)
        if return_attention:
            return logits, attn_layers
        return logits


class NanoTabPFNClassifier:
    """Scikit-learn style binary classifier wrapper around NanoTabPFNModel."""

    def __init__(
        self,
        model: Optional[NanoTabPFNModel] = None,
        device: Optional[Union[str, torch.device]] = None,
        batch_test_size: Optional[int] = None,
    ) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.model = model if model is not None else NanoTabPFNModel()
        self.model.to(self.device)
        self.batch_test_size = batch_test_size
        self.classes_: Optional[np.ndarray] = None
        self._X_train: Optional[np.ndarray] = None
        self._y_train: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "NanoTabPFNClassifier":
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_raw = np.asarray(y_train).reshape(-1)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D X_train, got shape {X_arr.shape}")
        if X_arr.shape[0] != y_raw.shape[0]:
            raise ValueError("X_train and y_train row count mismatch")
        classes = np.unique(y_raw)
        if len(classes) != 2:
            raise ValueError(f"NanoTabPFNClassifier expects binary targets, got {classes}")
        self.classes_ = classes
        self._X_train = X_arr
        self._y_train = (y_raw == classes[1]).astype(np.float32)
        return self

    @torch.no_grad()
    def predict_proba(
        self,
        X_test: np.ndarray,
        return_attention: bool = False,
        average_heads: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, list[Tuple[torch.Tensor, torch.Tensor]]]]:
        if self._X_train is None or self._y_train is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X_te = np.asarray(X_test, dtype=np.float32)
        if X_te.ndim != 2 or X_te.shape[1] != self._X_train.shape[1]:
            raise ValueError(f"Expected X_test with {self._X_train.shape[1]} features, got {X_te.shape}")

        self.model.eval()
        sep = self._X_train.shape[0]
        if self.batch_test_size is not None and not return_attention and X_te.shape[0] > self.batch_test_size:
            chunks = []
            for start in range(0, X_te.shape[0], self.batch_test_size):
                chunks.append(self.predict_proba(X_te[start : start + self.batch_test_size], return_attention=False))
            return np.concatenate(chunks, axis=0)

        x_full = np.concatenate([self._X_train, X_te], axis=0)
        x_t = torch.from_numpy(x_full).unsqueeze(0).to(self.device)
        y_t = torch.from_numpy(self._y_train).unsqueeze(0).to(self.device)

        if return_attention:
            logits, attn_layers = self.model((x_t, y_t), single_eval_pos=sep, return_attention=True)
            probs = torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy()
            if average_heads:
                attn_layers = [(fw.mean(dim=2), dw.mean(dim=2)) for fw, dw in attn_layers]
            return probs, attn_layers

        logits = self.model((x_t, y_t), single_eval_pos=sep, return_attention=False)
        return torch.softmax(logits.squeeze(0), dim=-1).cpu().numpy()

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X_test, return_attention=False)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "NanoTabPFNClassifier":
        dev = torch.device(device) if device is not None else torch.device("cpu")
        ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
        cfg = ckpt.get("model_config", {})
        model = NanoTabPFNModel(**cfg)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return cls(model=model, device=dev)


def verify_model_invariants(model: Optional[NanoTabPFNModel] = None, seed: int = 0) -> dict[str, float]:
    """Programmatically assert exact 356,066 params, permutation invariance, and zero test-to-test leakage."""
    torch.manual_seed(seed)
    m = model if model is not None else NanoTabPFNModel()
    m.eval()

    n_params = count_parameters(m)
    assert n_params == EXACT_NANO_TABPFN_PARAMS, (
        f"Expected exact {EXACT_NANO_TABPFN_PARAMS} params, got {n_params}"
    )

    B, N_tr, N_te, F_dim = 2, 24, 10, 8
    N = N_tr + N_te
    x = torch.randn(B, N, F_dim)
    y = torch.randint(0, 2, (B, N_tr)).float()

    with torch.no_grad():
        logits_base, attns = m((x, y), single_eval_pos=N_tr, return_attention=True)
        logits_fast = m((x, y), single_eval_pos=N_tr, return_attention=False)
        attn_mode_diff = float((logits_base - logits_fast).abs().max().item())

        # 1) Feature column permutation invariance
        col_perm = torch.randperm(F_dim)
        logits_col = m((x[:, :, col_perm], y), single_eval_pos=N_tr)
        col_perm_diff = float((logits_base - logits_col).abs().max().item())

        # 2) Train row permutation invariance
        tr_perm = torch.randperm(N_tr)
        x_tr_perm = torch.cat([x[:, tr_perm, :], x[:, N_tr:, :]], dim=1)
        logits_tr = m((x_tr_perm, y[:, tr_perm]), single_eval_pos=N_tr)
        tr_perm_diff = float((logits_base - logits_tr).abs().max().item())

        # 3) Test row permutation equivariance
        te_perm = torch.randperm(N_te)
        x_te_perm = torch.cat([x[:, :N_tr, :], x[:, N_tr + te_perm, :]], dim=1)
        logits_te = m((x_te_perm, y), single_eval_pos=N_tr)
        te_perm_diff = float((logits_base[:, te_perm, :] - logits_te).abs().max().item())

        # 4) Zero test-to-test attention leakage: perturb test row 0 heavily, check rows 1..N_te-1
        x_leak = x.clone()
        x_leak[:, N_tr, :] = x_leak[:, N_tr, :] + 50.0
        logits_leak = m((x_leak, y), single_eval_pos=N_tr, return_attention=False)
        leak_diff = float((logits_fast[:, 1:, :] - logits_leak[:, 1:, :]).abs().max().item())

    assert len(attns) == m.num_layers
    for fw, dw in attns:
        assert fw.shape == (B, N, m.num_attention_heads, F_dim + 1, F_dim + 1)
        assert dw.shape == (B, F_dim + 1, m.num_attention_heads, N, N_tr)
    assert attn_mode_diff < 1e-5, f"return_attention changed logits by {attn_mode_diff}"
    assert col_perm_diff < 1e-5, f"Column permutation diff {col_perm_diff} >= 1e-5"
    assert tr_perm_diff < 1e-5, f"Train permutation diff {tr_perm_diff} >= 1e-5"
    assert te_perm_diff < 1e-5, f"Test permutation diff {te_perm_diff} >= 1e-5"
    assert leak_diff == 0.0, f"Test-to-test leakage detected: {leak_diff}"

    return {
        "n_params": float(n_params),
        "attn_mode_diff": attn_mode_diff,
        "col_perm_diff": col_perm_diff,
        "train_perm_diff": tr_perm_diff,
        "test_perm_diff": te_perm_diff,
        "test_to_test_leak_diff": leak_diff,
    }
