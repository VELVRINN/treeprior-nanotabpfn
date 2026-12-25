"""Generate the Stage 1B Kaggle Cloud GPU Evaluation & 5-Mechanistic-Probe Kernel.

Creates `kaggle_kernels/p1_eval_suite/` (`avioon/door22-p1-eval-suite`), attaching all 3
Stage 1A training kernels directly via `kernel_sources` (zero manual dataset uploads!):
  - avioon/door22-p1-train-mlp
  - avioon/door22-p1-train-tree
  - avioon/door22-p1-train-hybrid

Produces on Kaggle GPU:
  1. `phase1_training_summary.json` (consolidated from all 3 Stage 1A summaries)
  2. `phase1_openml_28.json` (28 OpenML datasets x 15 checkpoints x 5 folds x 2 tracks + full stats)
  3. `phase1_mechanistic_probes.json` (all 5 mechanistic probes + Sprout metrics)
  4. `phase1_sprout_grids.npz` (80x80 2D surfaces across steps {0,250,1000,2500}, 1D step, L3 attention)
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


EVAL_SCRIPT_BODY = r'''"""Stage 1B Kaggle Cloud GPU Evaluation Suite: 28 OpenML Datasets + 5 Mechanistic Probes."""
from __future__ import annotations

import base64
import json
import math
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "openml", "lightgbm", "schedulefree"])

WORK_DIR = Path("/kaggle/working")
PKG_DIR = WORK_DIR / "nanotabpfn_tree"
PKG_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in PKG.items():
    (PKG_DIR / fname).write_bytes(base64.b64decode(b64))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

MANIFEST = json.loads(base64.b64decode(MANIFEST_B64).decode("utf-8"))

import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import ortho_group, spearmanr, wilcoxon
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from nanotabpfn_tree.data_suite import (
    SUITE_28_SPECS,
    configure_openml_cache,
    get_5fold_splits,
    load_openml_dataset,
    map_binary_target_from_train,
    preprocess_fold_linear,
    preprocess_fold_numeric,
    stratified_context_subsample,
)
from nanotabpfn_tree.model import EXACT_NANO_TABPFN_PARAMS, NanoTabPFNClassifier, NanoTabPFNModel, count_parameters
from nanotabpfn_tree.priors import PriorConfig, sample_prior_batch

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
PRIORS = ["mlp_prior", "tree_prior", "hybrid_50_50"]
SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Checkpoint Discovery & Loading
# ---------------------------------------------------------------------------
def discover_stage1a_files() -> Tuple[Dict[str, Path], Dict[str, Any]]:
    input_root = Path("/kaggle/input")
    ckpts: Dict[str, Path] = {}
    summaries: Dict[str, Any] = {}
    for p in input_root.rglob("*.pt"):
        ckpts[p.stem] = p
    for p in input_root.rglob("train_summary_*.json"):
        data = json.loads(p.read_text())
        summaries[data["short_name"]] = data
    print(f"Discovered {len(ckpts)} checkpoints and {len(summaries)} training summaries under {input_root}", flush=True)
    for pr in PRIORS:
        for s in SEEDS:
            key = f"{pr}_s{s}"
            assert key in ckpts, f"Missing required checkpoint: {key} (found: {sorted(ckpts.keys())})"
    return ckpts, summaries


def load_model(path: Path) -> NanoTabPFNModel:
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    m = NanoTabPFNModel(**ckpt.get("model_config", {})).to(DEVICE)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()
    assert count_parameters(m) == EXACT_NANO_TABPFN_PARAMS
    return m


# ---------------------------------------------------------------------------
# Calibration, JSD, and Exact Paired Statistical Helpers
# ---------------------------------------------------------------------------
def adaptive_ece(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Equal-mass Adaptive ECE (B=10 for n>=500, B=5 for n<500)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = len(y)
    n_bins = 10 if n >= 500 else 5
    order = np.argsort(p)
    y_s = y[order]
    p_s = p[order]
    bins = np.array_split(np.arange(n), n_bins)
    ece = 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        ece += (len(idx) / float(n)) * abs(float(y_s[idx].mean()) - float(p_s[idx].mean()))
    return float(ece)


def brier_skill_score(y_true: np.ndarray, probs: np.ndarray, p_clim: float) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    bs = float(np.mean((y - p) ** 2))
    bs_clim = float(np.mean((y - p_clim) ** 2))
    if bs_clim < 1e-12:
        return 0.0
    return float(1.0 - bs / bs_clim)


def binary_entropy_bits_np(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(pc * np.log2(pc) + (1.0 - pc) * np.log2(1.0 - pc))


def cross_seed_jsd_bits(seed_probs_list: List[np.ndarray]) -> float:
    """Mean Jensen-Shannon Divergence (bits) across S=5 seeds per test row."""
    arr = np.stack(seed_probs_list, axis=0)  # (S, N_te)
    p_bar = arr.mean(axis=0)
    jsd = binary_entropy_bits_np(p_bar) - binary_entropy_bits_np(arr).mean(axis=0)
    return float(np.maximum(jsd, 0.0).mean())


def binary_kl_bits(p: np.ndarray, q: np.ndarray) -> float:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    qc = np.clip(q, 1e-7, 1.0 - 1e-7)
    kl = pc * np.log2(pc / qc) + (1.0 - pc) * np.log2((1.0 - pc) / (1.0 - qc))
    return float(np.mean(kl))


def paired_contrast_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    higher_is_better: bool = True,
    n_boot: int = 10_000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Dataset-level paired Wilcoxon, 10,000-resample bootstrap 95% CI, Cohen's d, and ROPE W/T/L."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diff = (a - b) if higher_is_better else (b - a)  # positive = A beats B
    n = len(diff)

    mean_d = float(diff.mean())
    med_d = float(np.median(diff))
    sd_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    cohens_d = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0

    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) >= 1:
        w_res = wilcoxon(nz, alternative="two-sided", method="exact" if len(nz) <= 25 else "auto")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)
    else:
        w_stat, w_p = 0.0, 1.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))

    def _rope(eps: float) -> Dict[str, int]:
        wins = int((diff > eps).sum())
        losses = int((diff < -eps).sum())
        ties = int(n - wins - losses)
        return {"wins": wins, "ties": ties, "losses": losses}

    return {
        "n_datasets": n,
        "mean_diff": round(mean_d, 5),
        "median_diff": round(med_d, 5),
        "std_diff": round(sd_d, 5),
        "cohens_d": round(cohens_d, 4),
        "ci95_mean": [round(ci_lo, 5), round(ci_hi, 5)],
        "wilcoxon_stat": round(w_stat, 2),
        "p_raw": round(w_p, 6),
        "rope_005": _rope(0.005),
        "rope_010": _rope(0.010),
    }


def apply_holm_bonferroni(contrasts: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    keys = list(contrasts.keys())
    m = len(keys)
    ordered = sorted(keys, key=lambda k: contrasts[k]["p_raw"])
    running_max = 0.0
    for rank, k in enumerate(ordered):
        adj = min(1.0, (m - rank) * contrasts[k]["p_raw"])
        running_max = max(running_max, adj)
        contrasts[k]["p_holm"] = round(running_max, 6)
    return contrasts


def permutation_spearman(x: np.ndarray, y: np.ndarray, n_perm: int = 10_000, seed: int = 42) -> Dict[str, float]:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(xv) < 3 or np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return {"rho": 0.0, "p_asymp": 1.0, "p_perm_10k": 1.0, "n": len(xv)}
    res = spearmanr(xv, yv)
    rho_obs = float(res.statistic)
    # Vectorized exact permutation test on rank-transformed vectors
    rx = np.argsort(np.argsort(xv)).astype(np.float64)
    ry = np.argsort(np.argsort(yv)).astype(np.float64)
    rx = (rx - rx.mean()) / (rx.std() + 1e-12)
    ry = (ry - ry.mean()) / (ry.std() + 1e-12)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(ry))
        r_p = float(np.dot(rx, ry[perm]) / len(ry))
        if abs(r_p) >= abs(rho_obs) - 1e-12:
            ge += 1
    p_perm = (ge + 1.0) / (n_perm + 1.0)
    return {
        "rho": round(rho_obs, 4),
        "p_asymp": round(float(res.pvalue), 6),
        "p_perm_10k": round(float(p_perm), 6),
        "n": int(len(xv)),
    }


# ---------------------------------------------------------------------------
# Part 1: 28-Dataset OpenML Evaluation (15 checkpoints x 5 folds x 2 tracks)
# ---------------------------------------------------------------------------
def run_openml_28_eval(
    models: Dict[str, Dict[int, NanoTabPFNModel]],
    hybrid_4000: NanoTabPFNModel | None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    configure_openml_cache(WORK_DIR / "openml_cache")
    manifest_by_name = {d["name"]: d for d in MANIFEST["datasets"]}
    cached_folds: Dict[str, List[Dict[str, Any]]] = {}

    tracks_results: Dict[str, List[Dict[str, Any]]] = {"matched_256": [], "full_train": []}

    print("=== Part 1: Evaluating 15 checkpoints across 28 OpenML datasets x 5 folds x 2 tracks ===", flush=True)
    for idx, spec in enumerate(SUITE_28_SPECS, start=1):
        t0 = time.perf_counter()
        X_df, y_raw, meta = load_openml_dataset(spec, cache_dir=WORK_DIR / "openml_cache")
        splits = get_5fold_splits(y_raw, seed=42)
        m_info = manifest_by_name[spec.name]

        ds_folds_cache = []
        for f_idx, (tr_idx, te_idx) in enumerate(splits):
            y_tr, y_te = map_binary_target_from_train(y_raw.iloc[tr_idx], y_raw.iloc[te_idx])
            X_tr_n, X_te_n = preprocess_fold_numeric(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            if len(y_tr) > 256:
                sub_idx, y_tr_m = stratified_context_subsample(
                    np.arange(len(y_tr))[:, None], y_tr, max_ctx=256, seed=42 + f_idx
                )
                sub_idx = sub_idx.ravel()
                X_tr_m = X_tr_n[sub_idx]
            else:
                X_tr_m, y_tr_m = X_tr_n, y_tr
            ds_folds_cache.append(
                {
                    "X_tr_full": X_tr_n,
                    "y_tr_full": y_tr,
                    "X_tr_256": X_tr_m,
                    "y_tr_256": y_tr_m,
                    "X_te": X_te_n,
                    "y_te": y_te,
                    "X_tr_df": X_df.iloc[tr_idx],
                    "X_te_df": X_df.iloc[te_idx],
                }
            )
        cached_folds[spec.name] = ds_folds_cache

        for track in ("matched_256", "full_train"):
            # Collect per-prior, per-seed, per-fold predictions
            entry: Dict[str, Any] = {
                "name": spec.name,
                "regime": spec.regime,
                "openml_id": meta["openml_id"],
                "n_rows": meta["n_rows"],
                "n_features": meta["n_features"],
                "n_cat": meta["n_cat"],
                "is_pure_numeric": meta["is_pure_numeric"],
                "in_noise_envelope_d_le_10": meta["in_noise_envelope_d_le_10"],
                "l2o_sensitivity_flag": spec.l2o_sensitivity_flag,
                "classical_delta_tree": m_info[f"classical_{track}"]["delta_tree"],
                "classical_best_tree_auroc": m_info[f"classical_{track}"]["best_tree_auroc"],
                "classical_best_smooth_auroc": m_info[f"classical_{track}"]["best_smooth_auroc"],
                "classical_lgbm_auroc": m_info[f"classical_{track}"]["lgbm"]["auroc_mean"],
                "classical_logreg_auroc": m_info[f"classical_{track}"]["logreg"]["auroc_mean"],
                "priors": {},
            }

            b_te_size = 512 if track == "matched_256" else 256
            for pr in PRIORS:
                seed_aucs_mat = np.zeros((len(SEEDS), 5), dtype=np.float64)
                seed_lls_mat = np.zeros((len(SEEDS), 5), dtype=np.float64)
                seed_bss_mat = np.zeros((len(SEEDS), 5), dtype=np.float64)
                seed_aces = []
                fold_seed_probs: List[List[np.ndarray]] = [[] for _ in range(5)]
                fold_y_te_list: List[np.ndarray] = []
                fold_p_clim_list: List[float] = []

                for s_i, s in enumerate(SEEDS):
                    clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE, batch_test_size=b_te_size)
                    pooled_p = []
                    pooled_y = []
                    for f_i, fd in enumerate(ds_folds_cache):
                        Xtr = fd["X_tr_256"] if track == "matched_256" else fd["X_tr_full"]
                        ytr = fd["y_tr_256"] if track == "matched_256" else fd["y_tr_full"]
                        Xte, yte = fd["X_te"], fd["y_te"]
                        clf.fit(Xtr, ytr)
                        p1 = np.clip(clf.predict_proba(Xte)[:, 1], 1e-6, 1.0 - 1e-6)
                        p_clim = float(ytr.mean())
                        seed_aucs_mat[s_i, f_i] = float(roc_auc_score(yte, p1))
                        seed_lls_mat[s_i, f_i] = float(log_loss(yte, p1, labels=[0, 1]))
                        seed_bss_mat[s_i, f_i] = brier_skill_score(yte, p1, p_clim)
                        pooled_p.append(p1)
                        pooled_y.append(yte)
                        fold_seed_probs[f_i].append(p1)
                        if s_i == 0:
                            fold_y_te_list.append(yte)
                            fold_p_clim_list.append(p_clim)
                    seed_aces.append(adaptive_ece(np.concatenate(pooled_y), np.concatenate(pooled_p)))

                # 5-seed ensemble & cross-seed JSD
                ens_aucs, ens_lls, ens_bss, fold_jsds = [], [], [], []
                ens_pooled_p = []
                for f_i in range(5):
                    p_ens = np.mean(fold_seed_probs[f_i], axis=0)
                    yte = fold_y_te_list[f_i]
                    ens_aucs.append(float(roc_auc_score(yte, p_ens)))
                    ens_lls.append(float(log_loss(yte, p_ens, labels=[0, 1])))
                    ens_bss.append(brier_skill_score(yte, p_ens, fold_p_clim_list[f_i]))
                    fold_jsds.append(cross_seed_jsd_bits(fold_seed_probs[f_i]))
                    ens_pooled_p.append(p_ens)
                ens_ace = adaptive_ece(np.concatenate(fold_y_te_list), np.concatenate(ens_pooled_p))

                seed_means_auc = seed_aucs_mat.mean(axis=1)  # (5,)
                seed_means_ll = seed_lls_mat.mean(axis=1)
                seed_means_bss = seed_bss_mat.mean(axis=1)

                entry["priors"][pr] = {
                    "auroc_mean": round(float(seed_means_auc.mean()), 5),
                    "auroc_sigma_seed": round(float(seed_means_auc.std(ddof=1)), 5),
                    "auroc_sigma_fold": round(float(seed_aucs_mat.std(axis=1, ddof=1).mean()), 5),
                    "auroc_per_seed": [round(float(v), 5) for v in seed_means_auc],
                    "log_loss_mean": round(float(seed_means_ll.mean()), 5),
                    "log_loss_sigma_seed": round(float(seed_means_ll.std(ddof=1)), 5),
                    "bss_mean": round(float(seed_means_bss.mean()), 5),
                    "ace_mean": round(float(np.mean(seed_aces)), 5),
                    "jsd_5seed_bits": round(float(np.mean(fold_jsds)), 5),
                    "ens5_auroc": round(float(np.mean(ens_aucs)), 5),
                    "ens5_log_loss": round(float(np.mean(ens_lls)), 5),
                    "ens5_bss": round(float(np.mean(ens_bss)), 5),
                    "ens5_ace": round(float(ens_ace), 5),
                    "ens5_ll_gain": round(float(np.mean(ens_lls) - seed_means_ll.mean()), 5),
                }

            # Also evaluate Hybrid-4000 (Seed 0) cleanly for comparison
            if hybrid_4000 is not None:
                clf4k = NanoTabPFNClassifier(model=hybrid_4000, device=DEVICE, batch_test_size=b_te_size)
                aucs4, lls4 = [], []
                for fd in ds_folds_cache:
                    Xtr = fd["X_tr_256"] if track == "matched_256" else fd["X_tr_full"]
                    ytr = fd["y_tr_256"] if track == "matched_256" else fd["y_tr_full"]
                    clf4k.fit(Xtr, ytr)
                    p1 = np.clip(clf4k.predict_proba(fd["X_te"])[:, 1], 1e-6, 1.0 - 1e-6)
                    aucs4.append(float(roc_auc_score(fd["y_te"], p1)))
                    lls4.append(float(log_loss(fd["y_te"], p1, labels=[0, 1])))
                entry["hybrid_4000_s0"] = {
                    "auroc_mean": round(float(np.mean(aucs4)), 5),
                    "log_loss_mean": round(float(np.mean(lls4)), 5),
                }

            tracks_results[track].append(entry)

        dt = time.perf_counter() - t0
        e256 = tracks_results["matched_256"][-1]
        m_a = e256["priors"]["mlp_prior"]["auroc_mean"]
        t_a = e256["priors"]["tree_prior"]["auroc_mean"]
        h_a = e256["priors"]["hybrid_50_50"]["auroc_mean"]
        print(
            f"  [{idx:2d}/28] {spec.regime} | {spec.name:30s} | @256 MLP={m_a:.4f} Tree={t_a:.4f} Hyb={h_a:.4f} "
            f"(T-M={t_a-m_a:+.4f}) ({dt:.1f}s)",
            flush=True,
        )

    # Aggregate rigorous dataset-level paired statistics
    def _summarize_subset(rows: List[Dict[str, Any]], metric: str, higher_is_better: bool) -> Dict[str, Any]:
        arrs = {pr: np.array([r["priors"][pr][metric] for r in rows], dtype=np.float64) for pr in PRIORS}
        contrasts = {
            "tree_vs_mlp": paired_contrast_stats(arrs["tree_prior"], arrs["mlp_prior"], higher_is_better, seed=101),
            "hybrid_vs_mlp": paired_contrast_stats(arrs["hybrid_50_50"], arrs["mlp_prior"], higher_is_better, seed=102),
            "hybrid_vs_tree": paired_contrast_stats(arrs["hybrid_50_50"], arrs["tree_prior"], higher_is_better, seed=103),
        }
        apply_holm_bonferroni(contrasts)
        return {
            "n_datasets": len(rows),
            "means": {pr: round(float(arrs[pr].mean()), 5) for pr in PRIORS},
            "medians": {pr: round(float(np.median(arrs[pr])), 5) for pr in PRIORS},
            "contrasts": contrasts,
        }

    stats_by_track: Dict[str, Any] = {}
    for track, rows in tracks_results.items():
        reg_a = [r for r in rows if r["regime"] == "A_tree"]
        reg_b = [r for r in rows if r["regime"] == "B_smooth"]
        l2o_all = [r for r in rows if not r["l2o_sensitivity_flag"]]
        l2o_a = [r for r in reg_a if not r["l2o_sensitivity_flag"]]
        num_all = [r for r in rows if r["is_pure_numeric"]]
        num_a = [r for r in reg_a if r["is_pure_numeric"]]
        num_b = [r for r in reg_b if r["is_pure_numeric"]]

        # Spearman dose-response rho(delta_tree, L = Tree - MLP)
        d_tree_all = np.array([r["classical_delta_tree"] for r in rows])
        lift_all = np.array([r["priors"]["tree_prior"]["auroc_mean"] - r["priors"]["mlp_prior"]["auroc_mean"] for r in rows])
        d_tree_a = np.array([r["classical_delta_tree"] for r in reg_a])
        lift_a = np.array([r["priors"]["tree_prior"]["auroc_mean"] - r["priors"]["mlp_prior"]["auroc_mean"] for r in reg_a])
        d_tree_b = np.array([r["classical_delta_tree"] for r in reg_b])
        lift_b = np.array([r["priors"]["tree_prior"]["auroc_mean"] - r["priors"]["mlp_prior"]["auroc_mean"] for r in reg_b])

        # Variance decomposition summary
        var_decomp = {}
        for pr in PRIORS:
            var_decomp[pr] = {
                "mean_sigma_seed": round(float(np.mean([r["priors"][pr]["auroc_sigma_seed"] for r in rows])), 5),
                "mean_sigma_fold": round(float(np.mean([r["priors"][pr]["auroc_sigma_fold"] for r in rows])), 5),
                "mean_jsd_bits": round(float(np.mean([r["priors"][pr]["jsd_5seed_bits"] for r in rows])), 5),
                "mean_ens5_ll_gain": round(float(np.mean([r["priors"][pr]["ens5_ll_gain"] for r in rows])), 5),
            }

        stats_by_track[track] = {
            "auroc": {
                "full_28": _summarize_subset(rows, "auroc_mean", True),
                "regime_a_14": _summarize_subset(reg_a, "auroc_mean", True),
                "regime_b_14": _summarize_subset(reg_b, "auroc_mean", True),
            },
            "log_loss": {
                "full_28": _summarize_subset(rows, "log_loss_mean", False),
                "regime_a_14": _summarize_subset(reg_a, "log_loss_mean", False),
                "regime_b_14": _summarize_subset(reg_b, "log_loss_mean", False),
            },
            "bss": {
                "full_28": _summarize_subset(rows, "bss_mean", True),
                "regime_a_14": _summarize_subset(reg_a, "bss_mean", True),
                "regime_b_14": _summarize_subset(reg_b, "bss_mean", True),
            },
            "ace": {
                "full_28": _summarize_subset(rows, "ace_mean", False),
                "regime_a_14": _summarize_subset(reg_a, "ace_mean", False),
                "regime_b_14": _summarize_subset(reg_b, "ace_mean", False),
            },
            "ens5_auroc": {
                "full_28": _summarize_subset(rows, "ens5_auroc", True),
                "regime_a_14": _summarize_subset(reg_a, "ens5_auroc", True),
                "regime_b_14": _summarize_subset(reg_b, "ens5_auroc", True),
            },
            "spearman_dose_response": {
                "full_28": permutation_spearman(d_tree_all, lift_all, n_perm=10_000, seed=42),
                "within_regime_a_14": permutation_spearman(d_tree_a, lift_a, n_perm=10_000, seed=43),
                "within_regime_b_14": permutation_spearman(d_tree_b, lift_b, n_perm=10_000, seed=44),
            },
            "sensitivity_l2o": {
                "full_26_auroc": _summarize_subset(l2o_all, "auroc_mean", True),
                "regime_a_12_auroc": _summarize_subset(l2o_a, "auroc_mean", True),
            },
            "sensitivity_pure_numeric": {
                "all_13_auroc": _summarize_subset(num_all, "auroc_mean", True),
                "regime_a_5_auroc": _summarize_subset(num_a, "auroc_mean", True),
                "regime_b_8_auroc": _summarize_subset(num_b, "auroc_mean", True),
            },
            "variance_and_ensemble": var_decomp,
            "classical_means": {
                "full_28_lgbm": round(float(np.mean([r["classical_lgbm_auroc"] for r in rows])), 5),
                "full_28_logreg": round(float(np.mean([r["classical_logreg_auroc"] for r in rows])), 5),
                "regime_a_lgbm": round(float(np.mean([r["classical_lgbm_auroc"] for r in reg_a])), 5),
                "regime_b_logreg": round(float(np.mean([r["classical_logreg_auroc"] for r in reg_b])), 5),
            },
        }

    openml_payload = {
        "tracks": tracks_results,
        "summary": stats_by_track,
    }
    return openml_payload, cached_folds


# ---------------------------------------------------------------------------
# Probe 1: Orthogonal Haar Rotation (13 purely numeric datasets x 5 folds x 10 Haar Q)
# ---------------------------------------------------------------------------
def run_probe1_haar_rotation(
    models: Dict[str, Dict[int, NanoTabPFNModel]],
    cached_folds: Dict[str, List[Dict[str, Any]]],
    openml_payload: Dict[str, Any],
) -> Dict[str, Any]:
    print("=== Probe 1: Orthogonal Haar Rotation (13 numeric datasets x 5 folds x 10 Q) ===", flush=True)
    numeric_names = [r["name"] for r in openml_payload["tracks"]["matched_256"] if r["is_pure_numeric"]]
    model_names = ["mlp_prior", "tree_prior", "hybrid_50_50", "logreg", "mlp_cls", "rf", "lgbm"]

    def _run_with_scaler(scaler_kind: str, n_rot: int) -> Dict[str, Any]:
        per_ds = []
        for ds_i, name in enumerate(numeric_names):
            folds = cached_folds[name]
            d = folds[0]["X_tr_256"].shape[1]
            rng_q = np.random.default_rng(7000 + ds_i)
            Qs = [ortho_group.rvs(d, random_state=rng_q).astype(np.float32) for _ in range(n_rot)]

            orig_scores = {m: [] for m in model_names}
            rot_scores = {m: np.zeros((5, n_rot), dtype=np.float64) for m in model_names}

            for f_i, fd in enumerate(folds):
                Xtr_raw, ytr = fd["X_tr_256"], fd["y_tr_256"]
                Xte_raw, yte = fd["X_te"], fd["y_te"]
                if scaler_kind == "quantile_normal":
                    sc = QuantileTransformer(
                        output_distribution="normal",
                        n_quantiles=min(200, len(Xtr_raw)),
                        random_state=42 + f_i,
                    )
                else:
                    sc = StandardScaler()
                Xtr_s = sc.fit_transform(Xtr_raw).astype(np.float32)
                Xte_s = sc.transform(Xte_raw).astype(np.float32)

                def _eval_all(Xtr_in: np.ndarray, Xte_in: np.ndarray) -> Dict[str, float]:
                    out_m: Dict[str, float] = {}
                    for pr in PRIORS:
                        aucs = []
                        for s in SEEDS:
                            clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE, batch_test_size=512)
                            clf.fit(Xtr_in, ytr)
                            aucs.append(float(roc_auc_score(yte, clf.predict_proba(Xte_in)[:, 1])))
                        out_m[pr] = float(np.mean(aucs))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        lr = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(Xtr_in, ytr)
                        out_m["logreg"] = float(roc_auc_score(yte, lr.predict_proba(Xte_in)[:, 1]))
                        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=250, random_state=42).fit(Xtr_in, ytr)
                        out_m["mlp_cls"] = float(roc_auc_score(yte, mlp.predict_proba(Xte_in)[:, 1]))
                        rf = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=42).fit(Xtr_in, ytr)
                        out_m["rf"] = float(roc_auc_score(yte, rf.predict_proba(Xte_in)[:, 1]))
                        lgbm = lgb.LGBMClassifier(
                            n_estimators=100, num_leaves=15, learning_rate=0.08,
                            min_child_samples=max(5, min(20, len(ytr)//20)),
                            n_jobs=1, verbose=-1, random_state=42,
                        ).fit(Xtr_in, ytr)
                        out_m["lgbm"] = float(roc_auc_score(yte, lgbm.predict_proba(Xte_in)[:, 1]))
                    return out_m

                base_m = _eval_all(Xtr_s, Xte_s)
                for m in model_names:
                    orig_scores[m].append(base_m[m])

                for r_i, Q in enumerate(Qs):
                    rm = _eval_all(Xtr_s @ Q, Xte_s @ Q)
                    for m in model_names:
                        rot_scores[m][f_i, r_i] = rm[m]

            row = {"name": name, "n_features": d, "models": {}}
            for m in model_names:
                orig_m = float(np.mean(orig_scores[m]))
                rot_per_q = rot_scores[m].mean(axis=0)  # (n_rot,)
                rot_m = float(rot_per_q.mean())
                row["models"][m] = {
                    "orig_auroc": round(orig_m, 5),
                    "rot_auroc_mean": round(rot_m, 5),
                    "delta_rot_drop": round(orig_m - rot_m, 5),
                    "rot_std": round(float(rot_per_q.std(ddof=1)) if n_rot > 1 else 0.0, 5),
                }
            per_ds.append(row)

        summary = {}
        for m in model_names:
            drops = np.array([r["models"][m]["delta_rot_drop"] for r in per_ds])
            stds = np.array([r["models"][m]["rot_std"] for r in per_ds])
            summary[m] = {
                "mean_orig_auroc": round(float(np.mean([r["models"][m]["orig_auroc"] for r in per_ds])), 5),
                "mean_rot_auroc": round(float(np.mean([r["models"][m]["rot_auroc_mean"] for r in per_ds])), 5),
                "mean_delta_rot_drop": round(float(drops.mean()), 5),
                "median_delta_rot_drop": round(float(np.median(drops)), 5),
                "mean_rot_std": round(float(stds.mean()), 5),
            }
        # Paired Wilcoxon on Delta_rot(Tree) - Delta_rot(MLP) (positive => Tree drops MORE under rotation)
        drop_tree = np.array([r["models"]["tree_prior"]["delta_rot_drop"] for r in per_ds])
        drop_mlp = np.array([r["models"]["mlp_prior"]["delta_rot_drop"] for r in per_ds])
        drop_hyb = np.array([r["models"]["hybrid_50_50"]["delta_rot_drop"] for r in per_ds])
        return {
            "scaler": scaler_kind,
            "n_rotations": n_rot,
            "n_datasets": len(per_ds),
            "summary": summary,
            "tree_minus_mlp_drop_stats": paired_contrast_stats(drop_tree, drop_mlp, True, seed=201),
            "hybrid_minus_mlp_drop_stats": paired_contrast_stats(drop_hyb, drop_mlp, True, seed=202),
            "tree_minus_hybrid_drop_stats": paired_contrast_stats(drop_tree, drop_hyb, True, seed=203),
            "per_dataset": per_ds,
        }

    primary_qn = _run_with_scaler("quantile_normal", n_rot=10)
    sanity_std = _run_with_scaler("standard_scaler", n_rot=5)
    print(
        f"  [Probe 1 QN] Drop: MLP={primary_qn['summary']['mlp_prior']['mean_delta_rot_drop']:+.4f} "
        f"Tree={primary_qn['summary']['tree_prior']['mean_delta_rot_drop']:+.4f} "
        f"Hyb={primary_qn['summary']['hybrid_50_50']['mean_delta_rot_drop']:+.4f} "
        f"LGBM={primary_qn['summary']['lgbm']['mean_delta_rot_drop']:+.4f} "
        f"(Tree-MLP p={primary_qn['tree_minus_mlp_drop_stats']['p_raw']:.4f})",
        flush=True,
    )
    return {"quantile_normal_10rot": primary_qn, "standard_scaler_5rot": sanity_std}


# ---------------------------------------------------------------------------
# Probe 2: Noise Injection (19 d<=10 datasets) + L1-L3 Attention + Noise x Rotation Collapse
# ---------------------------------------------------------------------------
def run_probe2_noise_and_attention(
    models: Dict[str, Dict[int, NanoTabPFNModel]],
    cached_folds: Dict[str, List[Dict[str, Any]]],
    openml_payload: Dict[str, Any],
) -> Dict[str, Any]:
    print("=== Probe 2: Uninformative Noise Injection (19 d<=10) + L1-L3 Attention + Noise x Rotation ===", flush=True)
    env_names = [r["name"] for r in openml_payload["tracks"]["matched_256"] if r["in_noise_envelope_d_le_10"]]
    num_names = [r["name"] for r in openml_payload["tracks"]["matched_256"] if r["is_pure_numeric"]]
    k_list = [0, 2, 5, 10]
    noise_seeds = [0, 1, 2]

    per_ds_noise = []
    attn_records = {pr: {f"L{l}": {"info_prop": [], "attn_ratio": [], "kl1": [], "kl2": []} for l in (1, 2, 3)} for pr in PRIORS}

    for ds_i, name in enumerate(env_names):
        folds = cached_folds[name]
        d = folds[0]["X_tr_256"].shape[1]
        ds_res = {"name": name, "d": d, "by_k": {}}

        for k in k_list:
            m_scores = {m: [] for m in PRIORS + ["lgbm", "logreg"]}
            n_rep = 1 if k == 0 else len(noise_seeds)

            for ns in range(n_rep):
                for f_i, fd in enumerate(folds):
                    Xtr, ytr = fd["X_tr_256"], fd["y_tr_256"]
                    Xte, yte = fd["X_te"], fd["y_te"]
                    if k > 0:
                        rng = np.random.default_rng(10_000 + ds_i * 100 + k * 10 + ns * 5 + f_i)
                        z_tr = rng.standard_normal((len(Xtr), k)).astype(np.float32)
                        z_te = rng.standard_normal((len(Xte), k)).astype(np.float32)
                        Xtr_k = np.concatenate([Xtr, z_tr], axis=1)
                        Xte_k = np.concatenate([Xte, z_te], axis=1)
                    else:
                        Xtr_k, Xte_k = Xtr, Xte

                    for pr in PRIORS:
                        s_aucs = []
                        for s in SEEDS:
                            clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE, batch_test_size=512)
                            clf.fit(Xtr_k, ytr)
                            # Extract Hu & Ghelichi L1-L3 feature attention on Fold 0, k=5, noise_seed=0
                            if k == 5 and f_i == 0 and ns == 0:
                                probs, attns = clf.predict_proba(Xte_k[:128], return_attention=True, average_heads=True)
                                if len(Xte_k) > 128:
                                    p_full = clf.predict_proba(Xte_k)[:, 1]
                                else:
                                    p_full = probs[:, 1]
                                sep = len(Xtr_k)
                                total_f = d + k
                                u_all = np.full(total_f, 1.0 / total_f)
                                q_info = np.concatenate([np.full(d, 1.0 / d), np.full(k, 1e-8)])
                                q_info = q_info / q_info.sum()
                                for l_idx, (fw, _) in enumerate(attns, start=1):
                                    # fw: (1, N, F+1, F+1) -> test rows, target query token -1, over F feature cols
                                    a_feat = fw[0, sep:, -1, :total_f].mean(dim=0).cpu().numpy().astype(np.float64)
                                    a_feat = np.clip(a_feat, 1e-8, None)
                                    a_feat = a_feat / a_feat.sum()
                                    info_p = float(a_feat[:d].sum())
                                    mean_info = float(a_feat[:d].mean())
                                    mean_noise = float(a_feat[d:].mean())
                                    ratio = mean_info / max(mean_noise, 1e-8)
                                    kl1 = float(np.sum(a_feat * np.log(a_feat / u_all)))
                                    kl2 = float(np.sum(a_feat * np.log(a_feat / q_info)))
                                    rec = attn_records[pr][f"L{l_idx}"]
                                    rec["info_prop"].append(info_p)
                                    rec["attn_ratio"].append(ratio)
                                    rec["kl1"].append(kl1)
                                    rec["kl2"].append(kl2)
                                s_aucs.append(float(roc_auc_score(yte, p_full)))
                            else:
                                s_aucs.append(float(roc_auc_score(yte, clf.predict_proba(Xte_k)[:, 1])))
                        m_scores[pr].append(float(np.mean(s_aucs)))

                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        sc = StandardScaler().fit(Xtr_k)
                        lr = LogisticRegression(C=1.0, max_iter=500, random_state=42).fit(sc.transform(Xtr_k), ytr)
                        m_scores["logreg"].append(float(roc_auc_score(yte, lr.predict_proba(sc.transform(Xte_k))[:, 1])))
                        lgbm = lgb.LGBMClassifier(
                            n_estimators=100, num_leaves=15, learning_rate=0.08,
                            min_child_samples=max(5, min(20, len(ytr)//20)),
                            n_jobs=1, verbose=-1, random_state=42,
                        ).fit(Xtr_k, ytr)
                        m_scores["lgbm"].append(float(roc_auc_score(yte, lgbm.predict_proba(Xte_k)[:, 1])))

            ds_res["by_k"][str(k)] = {m: round(float(np.mean(v)), 5) for m, v in m_scores.items()}
        per_ds_noise.append(ds_res)

    # Summarize AUROC degradation vs k
    noise_curve = {}
    for k in k_list:
        ks = str(k)
        noise_curve[ks] = {}
        for m in PRIORS + ["lgbm", "logreg"]:
            vals_k = np.array([r["by_k"][ks][m] for r in per_ds_noise])
            vals_0 = np.array([r["by_k"]["0"][m] for r in per_ds_noise])
            noise_curve[ks][m] = {
                "auroc_mean": round(float(vals_k.mean()), 5),
                "degradation_mean": round(float((vals_k - vals_0).mean()), 5),
            }
        # Paired test on degradation at k: Tree vs MLP (less negative = better)
        if k > 0:
            deg_t = np.array([r["by_k"][ks]["tree_prior"] - r["by_k"]["0"]["tree_prior"] for r in per_ds_noise])
            deg_m = np.array([r["by_k"][ks]["mlp_prior"] - r["by_k"]["0"]["mlp_prior"] for r in per_ds_noise])
            deg_h = np.array([r["by_k"][ks]["hybrid_50_50"] - r["by_k"]["0"]["hybrid_50_50"] for r in per_ds_noise])
            noise_curve[ks]["tree_vs_mlp_retention"] = paired_contrast_stats(deg_t, deg_m, True, seed=300 + k)
            noise_curve[ks]["hybrid_vs_mlp_retention"] = paired_contrast_stats(deg_h, deg_m, True, seed=350 + k)

    attn_summary = {}
    for pr in PRIORS:
        attn_summary[pr] = {}
        for l in (1, 2, 3):
            rec = attn_records[pr][f"L{l}"]
            attn_summary[pr][f"L{l}"] = {k: round(float(np.mean(v)), 5) for k, v in rec.items()}

    # Noise x Rotation Collapse on 13 purely numeric datasets (k=5 + 5 Haar Q in O(d+5))
    collapse_rows = []
    for ds_i, name in enumerate(num_names):
        folds = cached_folds[name]
        d = folds[0]["X_tr_256"].shape[1]
        k = 5
        rng = np.random.default_rng(20_000 + ds_i)
        Qs = [ortho_group.rvs(d + k, random_state=rng).astype(np.float32) for _ in range(5)]
        scores_unrot = {pr: [] for pr in PRIORS}
        scores_rot = {pr: [] for pr in PRIORS}
        for f_i, fd in enumerate(folds):
            Xtr_r, ytr = fd["X_tr_256"], fd["y_tr_256"]
            Xte_r, yte = fd["X_te"], fd["y_te"]
            sc = QuantileTransformer(
                output_distribution="normal", n_quantiles=min(200, len(Xtr_r)), random_state=42 + f_i
            )
            Xtr_s = sc.fit_transform(Xtr_r).astype(np.float32)
            Xte_s = sc.transform(Xte_r).astype(np.float32)
            z_tr = rng.standard_normal((len(Xtr_s), k)).astype(np.float32)
            z_te = rng.standard_normal((len(Xte_s), k)).astype(np.float32)
            Xtr_k = np.concatenate([Xtr_s, z_tr], axis=1)
            Xte_k = np.concatenate([Xte_s, z_te], axis=1)
            for pr in PRIORS:
                u_s, r_s = [], []
                for s in SEEDS:
                    clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE, batch_test_size=512)
                    clf.fit(Xtr_k, ytr)
                    u_s.append(float(roc_auc_score(yte, clf.predict_proba(Xte_k)[:, 1])))
                    for Q in Qs:
                        clf.fit(Xtr_k @ Q, ytr)
                        r_s.append(float(roc_auc_score(yte, clf.predict_proba(Xte_k @ Q)[:, 1])))
                scores_unrot[pr].append(float(np.mean(u_s)))
                scores_rot[pr].append(float(np.mean(r_s)))
        collapse_rows.append(
            {
                "name": name,
                "unrot_k5": {pr: round(float(np.mean(scores_unrot[pr])), 5) for pr in PRIORS},
                "rot_k5": {pr: round(float(np.mean(scores_rot[pr])), 5) for pr in PRIORS},
            }
        )

    tm_unrot = np.array([r["unrot_k5"]["tree_prior"] - r["unrot_k5"]["mlp_prior"] for r in collapse_rows])
    tm_rot = np.array([r["rot_k5"]["tree_prior"] - r["rot_k5"]["mlp_prior"] for r in collapse_rows])
    collapse_summary = {
        "n_datasets": len(collapse_rows),
        "mean_unrot_k5": {pr: round(float(np.mean([r["unrot_k5"][pr] for r in collapse_rows])), 5) for pr in PRIORS},
        "mean_rot_k5": {pr: round(float(np.mean([r["rot_k5"][pr] for r in collapse_rows])), 5) for pr in PRIORS},
        "tree_minus_mlp_unrot_k5": round(float(tm_unrot.mean()), 5),
        "tree_minus_mlp_rot_k5": round(float(tm_rot.mean()), 5),
        "collapse_shift_stats": paired_contrast_stats(tm_unrot, tm_rot, True, seed=399),
        "per_dataset": collapse_rows,
    }
    print(
        f"  [Probe 2] k=10 deg: MLP={noise_curve['10']['mlp_prior']['degradation_mean']:+.4f} "
        f"Tree={noise_curve['10']['tree_prior']['degradation_mean']:+.4f} "
        f"Hyb={noise_curve['10']['hybrid_50_50']['degradation_mean']:+.4f} | "
        f"L3 AttnRatio: MLP={attn_summary['mlp_prior']['L3']['attn_ratio']:.3f} "
        f"Tree={attn_summary['tree_prior']['L3']['attn_ratio']:.3f} | "
        f"Collapse(T-M): {collapse_summary['tree_minus_mlp_unrot_k5']:+.4f} -> {collapse_summary['tree_minus_mlp_rot_k5']:+.4f}",
        flush=True,
    )
    return {
        "n_datasets_envelope": len(per_ds_noise),
        "noise_degradation_curve": noise_curve,
        "layer_feature_attention_k5": attn_summary,
        "noise_x_rotation_collapse": collapse_summary,
        "per_dataset_noise": per_ds_noise,
    }


# ---------------------------------------------------------------------------
# Probe 3: Smoothness Curve + 2D Boundary Roughness & Evolution Grids + L3 Row Attribution
# ---------------------------------------------------------------------------
def _axis_alignment_energy(grid: np.ndarray) -> float:
    """Axis-alignment energy fraction in [0.5, 1.0]: mean(max(|gx|,|gy|)^2) / mean(gx^2+gy^2)."""
    gy, gx = np.gradient(grid)
    num = np.mean(np.maximum(np.abs(gx), np.abs(gy)) ** 2)
    den = np.mean(gx ** 2 + gy ** 2) + 1e-12
    return float(num / den)


def run_probe3_smoothness_and_grids(
    models: Dict[str, Dict[int, NanoTabPFNModel]],
    ckpt_paths: Dict[str, Path],
    cached_folds: Dict[str, List[Dict[str, Any]]],
    openml_payload: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    print("=== Probe 3: Gaussian Target Smoothing + 80x80 2D Evolution Grids + L3 Row Attribution ===", flush=True)

    # 3A: Real-data Gaussian Target Smoothing on 13 purely numeric datasets
    num_names = [r["name"] for r in openml_payload["tracks"]["matched_256"] if r["is_pure_numeric"]]
    ells = [0.0, 0.15, 0.35, 0.70, 1.20]
    smooth_curve: Dict[str, Any] = {}
    for ell in ells:
        scores_by_pr = {pr: [] for pr in PRIORS}
        for ds_i, name in enumerate(num_names):
            fd = cached_folds[name][0]
            Xtr_r, ytr_orig = fd["X_tr_256"], fd["y_tr_256"]
            Xte_r, yte_orig = fd["X_te"], fd["y_te"]
            sc = StandardScaler().fit(Xtr_r)
            Xtr_s = sc.transform(Xtr_r).astype(np.float32)
            Xte_s = sc.transform(Xte_r).astype(np.float32)
            if ell == 0.0:
                ytr_use, yte_use = ytr_orig, yte_orig
            else:
                X_all = np.concatenate([Xtr_s, Xte_s], axis=0)
                y_all = np.concatenate([ytr_orig, yte_orig], axis=0).astype(np.float64)
                # Pairwise squared Euclidean distance normalized by feature dimension d
                d = X_all.shape[1]
                sq = np.sum((X_all[:, None, :] - X_all[None, :, :]) ** 2, axis=-1) / float(d)
                W = np.exp(-sq / (2.0 * ell * ell))
                p_sm = (W @ y_all) / np.maximum(W.sum(axis=1), 1e-12)
                thr = float(np.median(p_sm[: len(Xtr_s)]))
                y_sm = (p_sm >= thr).astype(np.int64)
                ytr_use, yte_use = y_sm[: len(Xtr_s)], y_sm[len(Xtr_s) :]
                if len(np.unique(ytr_use)) < 2 or len(np.unique(yte_use)) < 2:
                    continue
            for pr in PRIORS:
                aucs = []
                for s in SEEDS:
                    clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE, batch_test_size=512)
                    clf.fit(Xtr_s, ytr_use)
                    aucs.append(float(roc_auc_score(yte_use, clf.predict_proba(Xte_s)[:, 1])))
                scores_by_pr[pr].append(float(np.mean(aucs)))
        tm = np.array(scores_by_pr["tree_prior"]) - np.array(scores_by_pr["mlp_prior"])
        smooth_curve[f"{ell:.2f}"] = {
            "n_datasets": len(scores_by_pr["mlp_prior"]),
            "mlp_prior": round(float(np.mean(scores_by_pr["mlp_prior"])), 5),
            "tree_prior": round(float(np.mean(scores_by_pr["tree_prior"])), 5),
            "hybrid_50_50": round(float(np.mean(scores_by_pr["hybrid_50_50"])), 5),
            "tree_minus_mlp": round(float(tm.mean()), 5),
        }

    # 3B: Dense 80x80 2D surfaces + 1D step across steps {0, 250, 1000, 2500}
    rng = np.random.default_rng(2026)
    # 1) Axis-aligned 2x2 checkerboard
    X_chk = rng.uniform(-1.5, 1.5, size=(160, 2)).astype(np.float32)
    y_chk = ((X_chk[:, 0] > 0) ^ (X_chk[:, 1] > 0)).astype(np.int64)
    # 2) 45-degree rotated checkerboard
    theta = math.pi / 4.0
    R45 = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]], dtype=np.float32)
    X_r45 = rng.uniform(-1.5, 1.5, size=(160, 2)).astype(np.float32)
    X_r45_rot = X_r45 @ R45
    y_r45 = ((X_r45_rot[:, 0] > 0) ^ (X_r45_rot[:, 1] > 0)).astype(np.int64)
    # 3) Smooth two moons
    X_moon, y_moon = make_moons(n_samples=160, noise=0.18, random_state=42)
    X_moon = ((X_moon - X_moon.mean(axis=0)) / X_moon.std(axis=0)).astype(np.float32)
    y_moon = y_moon.astype(np.int64)
    # 4) 1D step function (padded to 2 dims with noise col? No, NanoTabPFN accepts F=1 or F=2 cleanly! Let's use F=1!)
    x1d_tr = rng.uniform(-2.0, 2.0, size=(120, 1)).astype(np.float32)
    y1d_tr = (x1d_tr[:, 0] > 0.0).astype(np.int64)
    x1d_grid = np.linspace(-2.0, 2.0, 200, dtype=np.float32)[:, None]

    gx = np.linspace(-1.8, 1.8, 80, dtype=np.float32)
    gy = np.linspace(-1.8, 1.8, 80, dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    grid_xy = np.stack([xx.ravel(), yy.ravel()], axis=1)  # (6400, 2)

    npz_dict: Dict[str, np.ndarray] = {
        "grid_x": gx,
        "grid_y": gy,
        "checker_X": X_chk,
        "checker_y": y_chk,
        "rot45_X": X_r45,
        "rot45_y": y_r45,
        "moons_X": X_moon,
        "moons_y": y_moon,
        "step1d_X": x1d_tr,
        "step1d_y": y1d_tr,
        "step1d_grid": x1d_grid[:, 0],
    }

    steps_evo = [0, 250, 1000, 2500]
    roughness_metrics: Dict[str, Any] = {pr: {} for pr in PRIORS}
    query_pt = np.array([[0.65, 0.65]], dtype=np.float32)
    npz_dict["attn_query_xy"] = query_pt[0]
    l3_row_attribution: Dict[str, Any] = {}

    for pr in PRIORS:
        for st in steps_evo:
            key = f"{pr}_s0_step{st}"
            m_st = load_model(ckpt_paths[key]) if key in ckpt_paths else models[pr][0]
            clf = NanoTabPFNClassifier(model=m_st, device=DEVICE, batch_test_size=640)

            st_metrics = {}
            for dname, Xd, yd in [
                ("checker", X_chk, y_chk),
                ("rot45", X_r45, y_r45),
                ("moons", X_moon, y_moon),
            ]:
                clf.fit(Xd, yd)
                p_grid = clf.predict_proba(grid_xy)[:, 1].reshape(80, 80).astype(np.float32)
                npz_dict[f"grid_{pr}_step{st}_{dname}"] = p_grid
                st_metrics[f"{dname}_axis_energy"] = round(_axis_alignment_energy(p_grid), 5)

            clf.fit(x1d_tr, y1d_tr)
            p1d = clf.predict_proba(x1d_grid)[:, 1].astype(np.float32)
            npz_dict[f"step1d_{pr}_step{st}"] = p1d
            dx = float(x1d_grid[1, 0] - x1d_grid[0, 0])
            st_metrics["step1d_max_slope"] = round(float(np.max(np.abs(np.gradient(p1d, dx)))), 4)
            roughness_metrics[pr][f"step{st}"] = st_metrics

            # Layer-3 datapoint-attention row attribution at step 2500 on checkerboard query [0.65, 0.65]
            if st == 2500:
                clf_a = NanoTabPFNClassifier(model=m_st, device=DEVICE)
                clf_a.fit(X_chk, y_chk)
                _, attns = clf_a.predict_proba(query_pt, return_attention=True, average_heads=True)
                # Layer 3 datapoint attention: (1, F+1, N, sep), target col = -1, query row = sep
                sep = len(X_chk)
                w_l3 = attns[2][1][0, -1, sep, :].cpu().numpy().astype(np.float32)
                w_l3 = w_l3 / max(float(w_l3.sum()), 1e-9)
                npz_dict[f"l3_dp_attn_{pr}"] = w_l3
                same_quad = (X_chk[:, 0] > 0) & (X_chk[:, 1] > 0)
                same_axis = (X_chk[:, 0] > 0) | (X_chk[:, 1] > 0)
                dists = np.linalg.norm(X_chk - query_pt[0], axis=1)
                l3_row_attribution[pr] = {
                    "same_quadrant_mass": round(float(w_l3[same_quad].sum()), 5),
                    "same_halfspace_mass": round(float(w_l3[same_axis].sum()), 5),
                    "opp_quadrant_mass": round(float(w_l3[~same_axis].sum()), 5),
                    "attn_weighted_mean_dist": round(float(np.sum(w_l3 * dists)), 5),
                    "top10_mass": round(float(np.sort(w_l3)[-10:].sum()), 5),
                }

    print(
        f"  [Probe 3] Checker axis energy @2500: MLP={roughness_metrics['mlp_prior']['step2500']['checker_axis_energy']:.4f} "
        f"Tree={roughness_metrics['tree_prior']['step2500']['checker_axis_energy']:.4f} "
        f"Hyb={roughness_metrics['hybrid_50_50']['step2500']['checker_axis_energy']:.4f} | "
        f"1D slope: MLP={roughness_metrics['mlp_prior']['step2500']['step1d_max_slope']:.2f} "
        f"Tree={roughness_metrics['tree_prior']['step2500']['step1d_max_slope']:.2f}",
        flush=True,
    )
    return {
        "gaussian_target_smoothing": smooth_curve,
        "boundary_roughness_evolution": roughness_metrics,
        "l3_datapoint_attribution_checker_q1": l3_row_attribution,
    }, npz_dict


# ---------------------------------------------------------------------------
# Probe 4: PriorFuse In-Context Geometry Switching (200 pure-MLP + 200 pure-Tree tables)
# ---------------------------------------------------------------------------
def run_probe4_priorfuse_switching(
    models: Dict[str, Dict[int, NanoTabPFNModel]],
    hybrid_4000: NanoTabPFNModel | None,
) -> Dict[str, Any]:
    print("=== Probe 4: PriorFuse In-Context Geometry Switching (200 MLP + 200 Tree x 5 n_train) ===", flush=True)
    n_train_grid = [10, 25, 50, 100, 140]
    n_tables = 200
    out: Dict[str, Any] = {}

    for domain_name, ptype, oracle_key in [
        ("pure_mlp_tables", "mlp_scm", "mlp_prior"),
        ("pure_tree_tables", "tree_scm", "tree_prior"),
    ]:
        gen_c = torch.Generator(device="cpu").manual_seed(99_999 if ptype == "mlp_scm" else 88_888)
        gen_f = torch.Generator(device="cpu").manual_seed(77_777 if ptype == "mlp_scm" else 66_666)
        cfg = PriorConfig(prior_type=ptype, fixed_bayes_acc=0.88, fixed_qy=0.50, max_noise_cols=2, calibrate=True)
        batch = sample_prior_batch(
            batch_size=n_tables,
            cfg=cfg,
            generator=gen_c,
            device=torch.device("cpu"),
            seq_len=200,
            num_features=10,
            single_eval_pos=140,
            func_generator=gen_f,
        )
        X_all = batch.x.numpy()  # (200, 200, 10)
        y_all = batch.y.numpy().astype(np.int64)

        domain_res = {}
        for n_tr in n_train_grid:
            lls = {k: [] for k in ["mlp_prior", "tree_prior", "hybrid_50_50", "hybrid_4000_s0"]}
            kl_h_to_tree, kl_h_to_mlp = [], []
            kl_h4k_to_tree, kl_h4k_to_mlp = [], []

            for i in range(n_tables):
                Xtr = X_all[i, :n_tr]
                ytr = y_all[i, :n_tr]
                Xte = X_all[i, 140:]
                yte = y_all[i, 140:]
                if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
                    continue

                pr_probs = {}
                for pr in PRIORS:
                    ps = []
                    for s in SEEDS:
                        clf = NanoTabPFNClassifier(model=models[pr][s], device=DEVICE)
                        clf.fit(Xtr, ytr)
                        ps.append(np.clip(clf.predict_proba(Xte)[:, 1], 1e-6, 1.0 - 1e-6))
                    p_mean = np.mean(ps, axis=0)
                    pr_probs[pr] = p_mean
                    lls[pr].append(float(np.mean([log_loss(yte, p, labels=[0, 1]) for p in ps])))

                kl_h_to_tree.append(binary_kl_bits(pr_probs["hybrid_50_50"], pr_probs["tree_prior"]))
                kl_h_to_mlp.append(binary_kl_bits(pr_probs["hybrid_50_50"], pr_probs["mlp_prior"]))

                if hybrid_4000 is not None:
                    clf4 = NanoTabPFNClassifier(model=hybrid_4000, device=DEVICE)
                    clf4.fit(Xtr, ytr)
                    p4 = np.clip(clf4.predict_proba(Xte)[:, 1], 1e-6, 1.0 - 1e-6)
                    lls["hybrid_4000_s0"].append(float(log_loss(yte, p4, labels=[0, 1])))
                    kl_h4k_to_tree.append(binary_kl_bits(p4, pr_probs["tree_prior"]))
                    kl_h4k_to_mlp.append(binary_kl_bits(p4, pr_probs["mlp_prior"]))

            oracle_ll = float(np.mean(lls[oracle_key]))
            hyb_ll = float(np.mean(lls["hybrid_50_50"]))
            row_n = {
                "n_eval_tables": len(lls["mlp_prior"]),
                "mlp_log_loss": round(float(np.mean(lls["mlp_prior"])), 5),
                "tree_log_loss": round(float(np.mean(lls["tree_prior"])), 5),
                "hybrid_2500_log_loss": round(hyb_ll, 5),
                "specialist_regret_2500": round(hyb_ll - oracle_ll, 5),
                "kl_hyb2500_to_tree_bits": round(float(np.mean(kl_h_to_tree)), 5),
                "kl_hyb2500_to_mlp_bits": round(float(np.mean(kl_h_to_mlp)), 5),
            }
            if hybrid_4000 is not None and lls["hybrid_4000_s0"]:
                h4_ll = float(np.mean(lls["hybrid_4000_s0"]))
                row_n.update(
                    {
                        "hybrid_4000_s0_log_loss": round(h4_ll, 5),
                        "specialist_regret_4000_s0": round(h4_ll - oracle_ll, 5),
                        "kl_hyb4000_to_tree_bits": round(float(np.mean(kl_h4k_to_tree)), 5),
                        "kl_hyb4000_to_mlp_bits": round(float(np.mean(kl_h4k_to_mlp)), 5),
                    }
                )
            domain_res[str(n_tr)] = row_n
        out[domain_name] = domain_res
        print(
            f"  [Probe 4 {domain_name}] n=10->140 Regret(2500): "
            f"{domain_res['10']['specialist_regret_2500']:+.4f} -> {domain_res['140']['specialist_regret_2500']:+.4f} | "
            f"KL->Tree vs KL->MLP @140: {domain_res['140']['kl_hyb2500_to_tree_bits']:.4f} vs {domain_res['140']['kl_hyb2500_to_mlp_bits']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Probe 5: 5-Seed Off-Prior-Support JSD & Amortization Error Reduction
# ---------------------------------------------------------------------------
def run_probe5_jsd_analysis(openml_payload: Dict[str, Any]) -> Dict[str, Any]:
    print("=== Probe 5: 5-Seed Cross-Seed JSD & Ensemble Amortization Analysis ===", flush=True)
    out = {}
    for track in ("matched_256", "full_train"):
        rows = openml_payload["tracks"][track]
        reg_a = [r for r in rows if r["regime"] == "A_tree"]
        reg_b = [r for r in rows if r["regime"] == "B_smooth"]
        d_tree = np.array([r["classical_delta_tree"] for r in rows])
        jsd_diff = np.array(
            [r["priors"]["tree_prior"]["jsd_5seed_bits"] - r["priors"]["mlp_prior"]["jsd_5seed_bits"] for r in rows]
        )
        out[track] = {
            "mean_jsd_bits_full_28": {pr: round(float(np.mean([r["priors"][pr]["jsd_5seed_bits"] for r in rows])), 5) for pr in PRIORS},
            "mean_jsd_bits_regime_a": {pr: round(float(np.mean([r["priors"][pr]["jsd_5seed_bits"] for r in reg_a])), 5) for pr in PRIORS},
            "mean_jsd_bits_regime_b": {pr: round(float(np.mean([r["priors"][pr]["jsd_5seed_bits"] for r in reg_b])), 5) for pr in PRIORS},
            "spearman_delta_tree_vs_jsd_diff": permutation_spearman(d_tree, jsd_diff, n_perm=10_000, seed=505),
            "ens5_log_loss_reduction": {
                pr: round(float(np.mean([r["priors"][pr]["ens5_ll_gain"] for r in rows])), 5) for pr in PRIORS
            },
            "ens5_auroc_gain": {
                pr: round(float(np.mean([r["priors"][pr]["ens5_auroc"] - r["priors"][pr]["auroc_mean"] for r in rows])), 5)
                for pr in PRIORS
            },
        }
    return out


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Stage 1B GPU Eval Suite | Device={DEVICE} ===", flush=True)
    ckpt_paths, train_summaries = discover_stage1a_files()

    models: Dict[str, Dict[int, NanoTabPFNModel]] = {pr: {} for pr in PRIORS}
    for pr in PRIORS:
        for s in SEEDS:
            models[pr][s] = load_model(ckpt_paths[f"{pr}_s{s}"])
    hybrid_4000 = load_model(ckpt_paths["hybrid_50_50_s0_step4000"]) if "hybrid_50_50_s0_step4000" in ckpt_paths else None

    # Save consolidated training summary
    (WORK_DIR / "phase1_training_summary.json").write_text(json.dumps(train_summaries, indent=2) + "\n")

    # Part 1: 28 OpenML datasets
    openml_payload, cached_folds = run_openml_28_eval(models, hybrid_4000)
    (WORK_DIR / "phase1_openml_28.json").write_text(json.dumps(openml_payload, indent=2) + "\n")

    # Part 2: All 5 mechanistic probes
    p1 = run_probe1_haar_rotation(models, cached_folds, openml_payload)
    p2 = run_probe2_noise_and_attention(models, cached_folds, openml_payload)
    p3, sprout_npz = run_probe3_smoothness_and_grids(models, ckpt_paths, cached_folds, openml_payload)
    p4 = run_probe4_priorfuse_switching(models, hybrid_4000)
    p5 = run_probe5_jsd_analysis(openml_payload)

    probes_payload = {
        "total_eval_wall_s": round(time.perf_counter() - t_start, 2),
        "device": str(DEVICE),
        "probe1_haar_rotation": p1,
        "probe2_noise_and_attention": p2,
        "probe3_smoothness_and_boundaries": p3,
        "probe4_priorfuse_switching": p4,
        "probe5_jsd_and_ensemble": p5,
    }
    (WORK_DIR / "phase1_mechanistic_probes.json").write_text(json.dumps(probes_payload, indent=2) + "\n")
    np.savez_compressed(WORK_DIR / "phase1_sprout_grids.npz", **sprout_npz)

    print(f"ALL STAGE 1B EVAL & 5 PROBES COMPLETE in {probes_payload['total_eval_wall_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    pkg_b64 = {}
    for name in ("__init__.py", "model.py", "priors.py", "train.py", "data_suite.py", "probes.py"):
        pkg_b64[name] = base64.b64encode((ROOT / "nanotabpfn_tree" / name).read_bytes()).decode("ascii")
    manifest_b64 = base64.b64encode(
        (ROOT / "results" / "data_manifest" / "openml_28_manifest.json").read_bytes()
    ).decode("ascii")

    kdir = ROOT / "kaggle_kernels" / "p1_eval_suite"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": "avioon/door22-p1-eval-suite",
        "title": "door22-p1-eval-suite",
        "code_file": "run_p1_eval_suite.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "enable_internet": "true",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [
            "avioon/door22-p1-train-mlp",
            "avioon/door22-p1-train-tree",
            "avioon/door22-p1-train-hybrid",
        ],
        "model_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    header = f"PKG = {json.dumps(pkg_b64, indent=2)}\nMANIFEST_B64 = {manifest_b64!r}\n\n"
    # Insert PKG & MANIFEST_B64 right after docstring & stdlib imports
    marker = 'WORK_DIR = Path("/kaggle/working")'
    script = EVAL_SCRIPT_BODY.replace(marker, header + marker, 1)
    (kdir / "run_p1_eval_suite.py").write_text(script)
    print(f"Built {kdir}/run_p1_eval_suite.py ({len(script)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
