"""Vectorized pure-PyTorch zero-confounder prior engine for TreePrior-nanoTabPFN.

Guarantees 100% shared covariates p(X) across MLPPrior, TreePrior, and HybridPrior,
changing ONLY the functional mapping f_raw(X), followed by mandatory 6-step per-dataset
zero-confounder calibration:
  1. Shared correlated Gaussian covariates p(X) (rho ~ U[0, 0.7] + 0-3 noise cols)
  2. Functional mapping f_raw(X) (MLPPrior, TreePrior oblivious ensemble, or HybridPrior)
  3. Non-degeneracy check + quantile-centering at q_y + unit standardization
  4. Vectorized probit bisection solving mean_i Phi(|f_tilde(x_i)| / sigma*) = A* (<1e-4 err)
  5. Bernoulli sampling y_i ~ Bernoulli(Phi(f_tilde(x_i) / sigma*))
  6. Vectorized row-permutation retry guaranteeing both classes {0, 1} exist in train split
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

SQRT2 = math.sqrt(2.0)


def normal_cdf(z: torch.Tensor) -> torch.Tensor:
    """Standard normal CDF Phi(z) in pure PyTorch."""
    return 0.5 * (1.0 + torch.erf(z / SQRT2))


def binary_entropy_bits(p: torch.Tensor) -> torch.Tensor:
    """Elementwise binary entropy H(p) in bits."""
    p_c = p.clamp(1e-7, 1.0 - 1e-7)
    return -(p_c * torch.log2(p_c) + (1.0 - p_c) * torch.log2(1.0 - p_c))


@dataclass
class PriorConfig:
    prior_type: str = "hybrid_50_50"  # "mlp_scm", "tree_scm", "hybrid_50_50", "naive_mlp", "naive_tree"
    tree_prob: float = 0.5
    min_features: int = 4
    max_features: int = 20
    min_seq_len: int = 64
    max_seq_len: int = 256
    min_eval_frac: float = 0.15
    max_eval_frac: float = 0.85
    rho_min: float = 0.0
    rho_max: float = 0.7
    max_noise_cols: int = 3
    qy_min: float = 0.35
    qy_max: float = 0.65
    bayes_acc_min: float = 0.75
    bayes_acc_max: float = 0.95
    fixed_bayes_acc: Optional[float] = None
    fixed_qy: Optional[float] = None
    bisection_steps: int = 22
    calibrate: bool = True
    # TreePrior structural hyperparameters
    min_trees: int = 4
    max_trees: int = 16
    min_depth: int = 2
    max_depth: int = 5
    # MLPPrior structural hyperparameters
    mlp_min_hidden: int = 16
    mlp_max_hidden: int = 48


@dataclass
class PriorBatch:
    x: torch.Tensor                 # (B, N, F) float32
    y: torch.Tensor                 # (B, N) float32 in {0.0, 1.0}
    single_eval_pos: int
    probs: torch.Tensor             # (B, N) true P(Y=1 | X)
    oracle_bayes_acc: torch.Tensor  # (B,) exact empirical mean max(p, 1-p)
    target_bayes_acc: torch.Tensor  # (B,) requested A*
    cond_entropy_bits: torch.Tensor # (B,) mean H(Y | X) in bits
    class1_rate: torch.Tensor       # (B,) empirical mean(y)
    is_tree: torch.Tensor           # (B,) bool mask of which datasets came from TreePrior
    active_mask: torch.Tensor       # (B, F) bool mask of informative columns


def sample_shared_covariates(
    batch_size: int,
    seq_len: int,
    num_features: int,
    cfg: PriorConfig,
    generator: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample correlated Gaussian covariates p(X) with random AR(1) correlation + 0-3 noise cols.

    Strictly identical distribution regardless of prior_type.
    """
    rho = cfg.rho_min + (cfg.rho_max - cfg.rho_min) * torch.rand(
        (batch_size,), generator=generator, device=device
    )
    eps = torch.randn((batch_size, seq_len, num_features), generator=generator, device=device)

    # Vectorized AR(1) covariance along feature dimension: Cov(z_j, z_k) = rho^|j-k|
    scale = torch.sqrt((1.0 - rho * rho).clamp(min=1e-6))
    cols = [eps[:, :, 0]]
    rho_2d = rho.unsqueeze(1)
    scale_2d = scale.unsqueeze(1)
    for j in range(1, num_features):
        cols.append(rho_2d * cols[-1] + scale_2d * eps[:, :, j])
    x = torch.stack(cols, dim=2)  # (B, N, F)

    # Permute columns per table so feature order carries zero correlation bias
    perm_keys = torch.rand((batch_size, num_features), generator=generator, device=device)
    col_perm = torch.argsort(perm_keys, dim=1)  # (B, F)
    x = torch.gather(x, 2, col_perm.unsqueeze(1).expand(-1, seq_len, -1))

    # Select 0..min(max_noise_cols, F-2) shared uninformative noise columns per table
    max_n = min(cfg.max_noise_cols, max(0, num_features - 2))
    n_noise = torch.randint(0, max_n + 1, (batch_size,), generator=generator, device=device)
    noise_order = torch.argsort(
        torch.rand((batch_size, num_features), generator=generator, device=device), dim=1
    )
    active_mask = noise_order >= n_noise.unsqueeze(1)  # (B, F), at least 2 active cols guaranteed
    return x, active_mask


def eval_mlp_raw(
    x: torch.Tensor,
    active_mask: torch.Tensor,
    cfg: PriorConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    """Evaluate smooth 2-3 layer MLP functional mapping f_raw(X) vectorized over batch B."""
    B, N, F_dim = x.shape
    device = x.device

    # Zero out uninformative noise columns
    h = x * active_mask.unsqueeze(1).to(x.dtype)  # (B, N, F)

    hidden_dim = int(
        torch.randint(cfg.mlp_min_hidden, cfg.mlp_max_hidden + 1, (1,), generator=generator, device=device).item()
    )
    n_hidden_layers = int(torch.randint(1, 3, (1,), generator=generator, device=device).item())  # 1 or 2 -> 2 or 3 linear layers
    act_choice = int(torch.randint(0, 3, (1,), generator=generator, device=device).item())

    def _apply_act(t: torch.Tensor) -> torch.Tensor:
        if act_choice == 0:
            return torch.tanh(t)
        if act_choice == 1:
            return F.gelu(t)
        return F.silu(t)

    # Layer 1: F -> hidden_dim (scaled by active fan_in so variance is matched regardless of noise cols)
    n_active = active_mask.float().sum(dim=1).clamp(min=1.0)  # (B,)
    fan_scale1 = torch.rsqrt(n_active).view(B, 1, 1) * 1.25
    w1 = torch.randn((B, F_dim, hidden_dim), generator=generator, device=device) * fan_scale1
    b1 = torch.randn((B, 1, hidden_dim), generator=generator, device=device) * 0.25
    h = _apply_act(torch.bmm(h, w1) + b1)

    if n_hidden_layers == 2:
        w2 = torch.randn((B, hidden_dim, hidden_dim), generator=generator, device=device) * (1.25 / math.sqrt(hidden_dim))
        b2 = torch.randn((B, 1, hidden_dim), generator=generator, device=device) * 0.25
        h = _apply_act(torch.bmm(h, w2) + b2)

    w_out = torch.randn((B, hidden_dim, 1), generator=generator, device=device) * (1.0 / math.sqrt(hidden_dim))
    b_out = torch.randn((B, 1, 1), generator=generator, device=device) * 0.1
    f_raw = (torch.bmm(h, w_out) + b_out).squeeze(-1)  # (B, N)
    return f_raw


def eval_tree_raw(
    x: torch.Tensor,
    active_mask: torch.Tensor,
    cfg: PriorConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    """Evaluate pure vectorized PyTorch Oblivious Decision-Tree Ensemble (NanoTabICL rand_tree_func style)."""
    B, N, F_dim = x.shape
    device = x.device
    T_max = cfg.max_trees
    D_max = cfg.max_depth
    n_leaves = 1 << D_max

    n_trees = torch.randint(cfg.min_trees, cfg.max_trees + 1, (B,), generator=generator, device=device)
    depths = torch.randint(cfg.min_depth, cfg.max_depth + 1, (B,), generator=generator, device=device)

    # Sample coordinate split_dims strictly from active columns per table
    probs_col = active_mask.float()  # (B, F)
    probs_col = probs_col / probs_col.sum(dim=1, keepdim=True).clamp(min=1.0)
    split_dims = torch.multinomial(
        probs_col, num_samples=T_max * D_max, replacement=True, generator=generator
    ).view(B, T_max, D_max)  # (B, T_max, D_max)

    # Gather X values along split_dims -> (B, N, T_max, D_max)
    flat_dims = split_dims.view(B, 1, T_max * D_max).expand(-1, N, -1)
    x_split = torch.gather(x, 2, flat_dims).view(B, N, T_max, D_max)

    # Empirical central-quantile thresholds in [0.15, 0.85] via vectorized sort + index gather
    x_sorted, _ = torch.sort(x_split, dim=1)  # (B, N, T_max, D_max)
    q = 0.15 + 0.70 * torch.rand((B, 1, T_max, D_max), generator=generator, device=device)
    q_idx = (q * float(N - 1)).long().clamp(0, N - 1)
    thresholds = torch.gather(x_sorted, 1, q_idx)  # (B, 1, T_max, D_max)

    # Bit-packed oblivious leaf indexing using active depth mask per table
    d_arange = torch.arange(D_max, device=device).view(1, 1, 1, D_max)
    depth_mask = (d_arange < depths.view(B, 1, 1, 1)).long()
    bits = (x_split > thresholds).long() * depth_mask
    bit_weights = (1 << torch.arange(D_max, device=device)).view(1, 1, 1, D_max)
    leaf_idx = (bits * bit_weights).sum(dim=-1)  # (B, N, T_max) in [0, 2^D_max - 1]

    # i.i.d. N(0, 1) leaf values averaged over each table's active n_trees
    leaves = torch.randn((B, T_max, n_leaves), generator=generator, device=device)
    idx_for_gather = leaf_idx.transpose(1, 2)  # (B, T_max, N)
    tree_vals = torch.gather(leaves, 2, idx_for_gather).transpose(1, 2)  # (B, N, T_max)

    t_arange = torch.arange(T_max, device=device).view(1, 1, T_max)
    tree_mask = (t_arange < n_trees.view(B, 1, 1)).to(x.dtype)
    f_raw = (tree_vals * tree_mask).sum(dim=-1) / n_trees.to(x.dtype).unsqueeze(1)  # (B, N)
    return f_raw


def solve_probit_sigma(
    f_tilde: torch.Tensor,
    target_bayes_acc: torch.Tensor,
    n_steps: int = 22,
    sigma_min: float = 1e-3,
    sigma_max: float = 1e2,
) -> torch.Tensor:
    """Vectorized log-space probit bisection solving mean_i Phi(|f_tilde_i| / sigma) = A*."""
    abs_f = f_tilde.abs()  # (B, N)
    B = f_tilde.shape[0]
    device = f_tilde.device
    lo = torch.full((B,), math.log(sigma_min), device=device, dtype=f_tilde.dtype)
    hi = torch.full((B,), math.log(sigma_max), device=device, dtype=f_tilde.dtype)

    for _ in range(n_steps):
        mid = 0.5 * (lo + hi)
        sigma = torch.exp(mid).unsqueeze(1)  # (B, 1)
        acc = normal_cdf(abs_f / sigma).mean(dim=1)  # (B,)
        # Higher sigma -> lower accuracy; if acc > target, need larger sigma -> raise lo
        too_high = acc > target_bayes_acc
        lo = torch.where(too_high, mid, lo)
        hi = torch.where(too_high, hi, mid)

    return torch.exp(0.5 * (lo + hi))  # (B,)


def _is_degenerate(f_raw: torch.Tensor) -> torch.Tensor:
    """Return boolean mask (B,) of tables with near-zero std or < 4 distinct values."""
    std = f_raw.std(dim=1)
    bad = (~torch.isfinite(std)) | (std < 1e-6)
    # Vectorized approximate distinct-value count via sorted neighbor diffs
    f_sorted, _ = torch.sort(f_raw, dim=1)
    n_jumps = ((f_sorted[:, 1:] - f_sorted[:, :-1]).abs() > 1e-7).sum(dim=1) + 1
    bad = bad | (n_jumps < 4)
    return bad


def _evaluate_raw_for_prior(
    x: torch.Tensor,
    active_mask: torch.Tensor,
    is_tree: torch.Tensor,
    cfg: PriorConfig,
    generator: torch.Generator,
) -> torch.Tensor:
    B, N, _ = x.shape
    out = torch.empty((B, N), device=x.device, dtype=x.dtype)
    tree_idx = torch.nonzero(is_tree, as_tuple=False).squeeze(-1)
    mlp_idx = torch.nonzero(~is_tree, as_tuple=False).squeeze(-1)
    if tree_idx.numel() > 0:
        out[tree_idx] = eval_tree_raw(x[tree_idx], active_mask[tree_idx], cfg, generator)
    if mlp_idx.numel() > 0:
        out[mlp_idx] = eval_mlp_raw(x[mlp_idx], active_mask[mlp_idx], cfg, generator)
    return out


def _ensure_both_classes_in_train(
    x: torch.Tensor,
    y: torch.Tensor,
    probs: torch.Tensor,
    single_eval_pos: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Guarantee both classes {0, 1} appear in y[:, :single_eval_pos] via vectorized row permutation."""
    B, N, _ = x.shape
    device = x.device
    for _ in range(8):
        tr_sum = y[:, :single_eval_pos].sum(dim=1)
        bad = (tr_sum < 1.0) | (tr_sum > float(single_eval_pos - 1))
        if not bool(bad.any()):
            return x, y, probs
        bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
        n_bad = bad_idx.numel()
        perm = torch.argsort(torch.rand((n_bad, N), generator=generator, device=device), dim=1)
        x[bad_idx] = torch.gather(x[bad_idx], 1, perm.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        y[bad_idx] = torch.gather(y[bad_idx], 1, perm)
        probs[bad_idx] = torch.gather(probs[bad_idx], 1, perm)

    # Deterministic fallback if random shuffles still missed a very rare single-class train split:
    tr_sum = y[:, :single_eval_pos].sum(dim=1)
    bad = (tr_sum < 1.0) | (tr_sum > float(single_eval_pos - 1))
    if bool(bad.any()):
        for b in torch.nonzero(bad, as_tuple=False).squeeze(-1).tolist():
            yb = y[b]
            total_pos = float(yb.sum().item())
            if 0.0 < total_pos < float(N):
                # Swap one opposite-class test row into slot 0
                target_cls = 1.0 if float(yb[:single_eval_pos].sum().item()) < 1.0 else 0.0
                cand = torch.nonzero(yb[single_eval_pos:] == target_cls, as_tuple=False)
                if cand.numel() > 0:
                    j = single_eval_pos + int(cand[0].item())
                    x[b, 0], x[b, j] = x[b, j].clone(), x[b, 0].clone()
                    y[b, 0], y[b, j] = y[b, j].clone(), y[b, 0].clone()
                    probs[b, 0], probs[b, j] = probs[b, j].clone(), probs[b, 0].clone()
            else:
                # Entire table collapsed (only possible in uncalibrated naive control)
                flip_pos = 0 if total_pos == float(N) else 0
                y[b, flip_pos] = 1.0 - y[b, flip_pos]
    return x, y, probs


def sample_prior_batch(
    batch_size: int,
    cfg: PriorConfig,
    generator: torch.Generator,
    device: Optional[torch.device] = None,
    seq_len: Optional[int] = None,
    num_features: Optional[int] = None,
    single_eval_pos: Optional[int] = None,
    func_generator: Optional[torch.Generator] = None,
) -> PriorBatch:
    """Sample one batched synthetic meta-learning episode with mandatory 6-step calibration.

    When `func_generator` is provided separately from `generator`, all covariate draws
    `(N, F, sep, X, active_mask, target_acc, q_y, y_u)` consume ONLY `generator`, guaranteeing
    bit-identical covariates and noise levels across MLPPrior, TreePrior, and HybridPrior
    on every single training step for the same seed.
    """
    dev = device if device is not None else torch.device("cpu")
    fgen = func_generator if func_generator is not None else generator

    N = (
        int(seq_len)
        if seq_len is not None
        else int(torch.randint(cfg.min_seq_len, cfg.max_seq_len + 1, (1,), generator=generator, device=dev).item())
    )
    F_dim = (
        int(num_features)
        if num_features is not None
        else int(torch.randint(cfg.min_features, cfg.max_features + 1, (1,), generator=generator, device=dev).item())
    )
    if single_eval_pos is None:
        lo_sep = max(8, int(round(cfg.min_eval_frac * N)))
        hi_sep = min(N - 8, int(round(cfg.max_eval_frac * N)))
        sep = int(torch.randint(lo_sep, max(lo_sep + 1, hi_sep + 1), (1,), generator=generator, device=dev).item())
    else:
        sep = int(single_eval_pos)

    # Step 1: 100% shared covariates p(X) + target calibration scalars from shared `generator`
    x, active_mask = sample_shared_covariates(batch_size, N, F_dim, cfg, generator, dev)
    if cfg.fixed_bayes_acc is not None:
        target_acc = torch.full((batch_size,), float(cfg.fixed_bayes_acc), device=dev, dtype=x.dtype)
    else:
        target_acc = cfg.bayes_acc_min + (cfg.bayes_acc_max - cfg.bayes_acc_min) * torch.rand(
            (batch_size,), generator=generator, device=dev
        )
    if cfg.fixed_qy is not None:
        qy = torch.full((batch_size,), float(cfg.fixed_qy), device=dev, dtype=x.dtype)
    else:
        qy = cfg.qy_min + (cfg.qy_max - cfg.qy_min) * torch.rand(
            (batch_size,), generator=generator, device=dev
        )
    y_uniform = torch.rand((batch_size, N), generator=generator, device=dev)

    # Determine dataset-level prior assignment from `fgen`
    pt = cfg.prior_type.lower()
    if pt in ("mlp_scm", "mlp", "naive_mlp"):
        is_tree = torch.zeros((batch_size,), dtype=torch.bool, device=dev)
    elif pt in ("tree_scm", "tree", "naive_tree"):
        is_tree = torch.ones((batch_size,), dtype=torch.bool, device=dev)
    elif pt in ("hybrid_50_50", "hybrid"):
        is_tree = torch.rand((batch_size,), generator=fgen, device=dev) < cfg.tree_prob
    else:
        raise ValueError(f"Unknown prior_type: {cfg.prior_type}")

    # Step 2: Functional mapping f_raw(X) strictly from `fgen`
    f_raw = _evaluate_raw_for_prior(x, active_mask, is_tree, cfg, fgen)

    # Resample only degenerate tables (if any)
    for _ in range(8):
        bad = _is_degenerate(f_raw)
        if not bool(bad.any()):
            break
        bad_idx = torch.nonzero(bad, as_tuple=False).squeeze(-1)
        f_raw[bad_idx] = _evaluate_raw_for_prior(
            x[bad_idx], active_mask[bad_idx], is_tree[bad_idx], cfg, fgen
        )

    if cfg.calibrate and pt not in ("naive_mlp", "naive_tree"):
        # Step 3: Quantile-center at q_y and unit-standardize
        f_sorted, _ = torch.sort(f_raw, dim=1)
        q_idx = (qy * float(N - 1)).long().clamp(0, N - 1).unsqueeze(1)
        center = torch.gather(f_sorted, 1, q_idx)  # (B, 1)
        f_std = f_raw.std(dim=1, keepdim=True) + 1e-8
        f_tilde = (f_raw - center) / f_std

        # Step 4: 22-step vectorized probit bisection matching exact Oracle Bayes Accuracy A*
        sigma_star = solve_probit_sigma(f_tilde, target_acc, n_steps=cfg.bisection_steps)
        probs = normal_cdf(f_tilde / sigma_star.unsqueeze(1))

        # Step 5: Sample y ~ Bernoulli(Phi(f_tilde / sigma*))
        y = (y_uniform < probs).to(x.dtype)

        # Step 6: Guarantee both classes exist in train split
        x, y, probs = _ensure_both_classes_in_train(x, y, probs, sep, fgen)
    else:
        # Uncalibrated Naive Control: reproduces the silent confounder trap!
        if pt == "naive_tree":
            bias_shift = 0.65 * torch.randn((batch_size, 1), generator=fgen, device=dev)
            raw_score = f_raw + bias_shift
        else:
            bias_shift = 0.90 * torch.randn((batch_size, 1), generator=fgen, device=dev)
            raw_score = 2.5 * f_raw + bias_shift
        naive_sigma = 0.15
        probs = normal_cdf(raw_score / naive_sigma)
        y = (y_uniform < probs).to(x.dtype)

    oracle_acc = torch.maximum(probs, 1.0 - probs).mean(dim=1)
    cond_ent = binary_entropy_bits(probs).mean(dim=1)
    class1 = y.mean(dim=1)

    return PriorBatch(
        x=x,
        y=y,
        single_eval_pos=sep,
        probs=probs,
        oracle_bayes_acc=oracle_acc,
        target_bayes_acc=target_acc,
        cond_entropy_bits=cond_ent,
        class1_rate=class1,
        is_tree=is_tree,
        active_mask=active_mask,
    )


class PriorDataStream:
    """Deterministic iterable generator yielding PriorBatch objects with split covariate/function RNGs."""

    def __init__(
        self,
        cfg: PriorConfig,
        batch_size: int = 32,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.seed = seed
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(seed)
        self.func_generator = torch.Generator(device=self.device)
        self.func_generator.manual_seed(seed + 100_003)

    def next_batch(
        self,
        seq_len: Optional[int] = None,
        num_features: Optional[int] = None,
        single_eval_pos: Optional[int] = None,
    ) -> PriorBatch:
        return sample_prior_batch(
            batch_size=self.batch_size,
            cfg=self.cfg,
            generator=self.generator,
            device=self.device,
            seq_len=seq_len,
            num_features=num_features,
            single_eval_pos=single_eval_pos,
            func_generator=self.func_generator,
        )


def compute_covariate_eigenvalue_summary(x_tables: torch.Tensor) -> Dict[str, float]:
    """Summarize top/median/min eigenvalues of per-table empirical correlation matrices."""
    # x_tables: (M, N, F)
    top_eigs = []
    min_eigs = []
    eff_ranks = []
    for i in range(x_tables.shape[0]):
        xi = x_tables[i]
        xi = xi - xi.mean(dim=0, keepdim=True)
        std = xi.std(dim=0, keepdim=True) + 1e-8
        xn = xi / std
        corr = (xn.T @ xn) / max(1, xi.shape[0] - 1)
        eigs = torch.linalg.eigvalsh(corr).clamp(min=1e-8)
        top_eigs.append(float(eigs[-1].item()))
        min_eigs.append(float(eigs[0].item()))
        p = eigs / eigs.sum()
        eff_ranks.append(float(torch.exp(-(p * torch.log(p)).sum()).item()))
    t = torch.tensor(top_eigs)
    mn = torch.tensor(min_eigs)
    er = torch.tensor(eff_ranks)
    return {
        "top_eig_mean": round(float(t.mean().item()), 4),
        "top_eig_std": round(float(t.std().item()), 4),
        "min_eig_mean": round(float(mn.mean().item()), 4),
        "effective_rank_mean": round(float(er.mean().item()), 4),
    }
