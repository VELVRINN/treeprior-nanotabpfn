"""500-table pre-training zero-confounder prior calibration audit (Phase 0).

Audits MLPPrior, TreePrior, and HybridPrior at:
  1. Fixed Oracle Bayes Accuracy A* = 0.85 (q_y = 0.50) -> verifies <0.005 exact matching
  2. Full training distribution A* ~ U[0.75, 0.95], q_y ~ U[0.35, 0.65]
  3. Uncalibrated Naive MLP vs Naive Tree controls -> reproduces silent confounder trap

Also measures generator throughput (batches/sec at B=32, N=128, F=12), shared covariate
eigenvalue equivalence, and classical separability (LightGBM vs LogisticRegression on
freshly sampled TreePrior vs MLPPrior tables).
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nanotabpfn_tree.priors import (
    PriorConfig,
    compute_covariate_eigenvalue_summary,
    sample_prior_batch,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "eval" / "phase0_prior_audit.json"


def _audit_one_prior(
    label: str,
    cfg: PriorConfig,
    n_tables: int = 500,
    batch_size: int = 25,
    seq_len: int = 128,
    num_features: int = 12,
    seed: int = 2026,
) -> Dict[str, Any]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    oracle_accs: List[float] = []
    target_accs: List[float] = []
    max_bisect_err = 0.0
    class1_rates: List[float] = []
    entropies: List[float] = []
    collapse_flags: List[float] = []
    train_single_class = 0
    tree_fracs: List[float] = []
    cov_samples: List[torch.Tensor] = []

    n_batches = n_tables // batch_size
    assert n_batches * batch_size == n_tables

    for b_idx in range(n_batches):
        batch = sample_prior_batch(
            batch_size=batch_size,
            cfg=cfg,
            generator=gen,
            device=torch.device("cpu"),
            seq_len=seq_len,
            num_features=num_features,
            single_eval_pos=seq_len // 2,
        )
        oracle_accs.extend(batch.oracle_bayes_acc.tolist())
        target_accs.extend(batch.target_bayes_acc.tolist())
        err = float((batch.oracle_bayes_acc - batch.target_bayes_acc).abs().max().item())
        max_bisect_err = max(max_bisect_err, err)
        c1 = batch.class1_rate
        class1_rates.extend(c1.tolist())
        entropies.extend(batch.cond_entropy_bits.tolist())
        min_cls = torch.minimum(c1, 1.0 - c1)
        collapse_flags.extend((min_cls < 0.05).float().tolist())
        tr_sum = batch.y[:, : batch.single_eval_pos].sum(dim=1)
        train_single_class += int(((tr_sum == 0) | (tr_sum == batch.single_eval_pos)).sum().item())
        tree_fracs.extend(batch.is_tree.float().tolist())
        if b_idx < 4:  # 100 tables for covariate eigenvalue check
            cov_samples.append(batch.x)

    # Throughput benchmark at B=32, variable N in [64, 256], F in [4, 20]
    t_gen = torch.Generator(device="cpu")
    t_gen.manual_seed(seed + 999)
    n_bench = 20
    # warmup
    sample_prior_batch(32, cfg, t_gen, device=torch.device("cpu"))
    t0 = time.perf_counter()
    for _ in range(n_bench):
        sample_prior_batch(32, cfg, t_gen, device=torch.device("cpu"))
    dt = time.perf_counter() - t0
    batches_per_sec = n_bench / max(dt, 1e-9)

    arr_acc = np.array(oracle_accs, dtype=np.float64)
    arr_c1 = np.array(class1_rates, dtype=np.float64)
    arr_ent = np.array(entropies, dtype=np.float64)
    arr_col = np.array(collapse_flags, dtype=np.float64)
    cov_summary = compute_covariate_eigenvalue_summary(torch.cat(cov_samples, dim=0))

    return {
        "label": label,
        "prior_type": cfg.prior_type,
        "calibrate": cfg.calibrate,
        "n_tables": n_tables,
        "oracle_bayes_acc_mean": round(float(arr_acc.mean()), 5),
        "oracle_bayes_acc_std": round(float(arr_acc.std()), 5),
        "target_bayes_acc_mean": round(float(np.mean(target_accs)), 5),
        "max_bisection_abs_err": round(max_bisect_err, 6),
        "class1_rate_mean": round(float(arr_c1.mean()), 5),
        "class1_rate_std": round(float(arr_c1.std()), 5),
        "cond_entropy_bits_mean": round(float(arr_ent.mean()), 5),
        "cond_entropy_bits_std": round(float(arr_ent.std()), 5),
        "collapse_rate_lt5pct": round(float(arr_col.mean()), 5),
        "train_single_class_count": int(train_single_class),
        "tree_fraction": round(float(np.mean(tree_fracs)), 4),
        "batches_per_sec_b32": round(batches_per_sec, 2),
        "covariate_eigs": cov_summary,
    }


def _classical_separability_check(n_tables: int = 60, seed: int = 777) -> Dict[str, Any]:
    """Verify LightGBM strongly beats LogisticRegression on TreePrior while LogReg is competitive on MLPPrior."""
    results: Dict[str, Any] = {}
    for ptype in ("mlp_scm", "tree_scm", "hybrid_50_50"):
        cfg = PriorConfig(
            prior_type=ptype,
            fixed_bayes_acc=0.88,
            fixed_qy=0.50,
            max_noise_cols=2,
            calibrate=True,
        )
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        batch = sample_prior_batch(
            batch_size=n_tables,
            cfg=cfg,
            generator=gen,
            device=torch.device("cpu"),
            seq_len=256,
            num_features=10,
            single_eval_pos=180,
        )
        sep = batch.single_eval_pos
        aucs_lr: List[float] = []
        aucs_lgb: List[float] = []
        for i in range(n_tables):
            X_tr = batch.x[i, :sep].numpy()
            y_tr = batch.y[i, :sep].numpy().astype(int)
            X_te = batch.x[i, sep:].numpy()
            y_te = batch.y[i, sep:].numpy().astype(int)
            if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
                continue
            sc = StandardScaler().fit(X_tr)
            lr = LogisticRegression(max_iter=500, random_state=42)
            lr.fit(sc.transform(X_tr), y_tr)
            p_lr = lr.predict_proba(sc.transform(X_te))[:, 1]
            aucs_lr.append(float(roc_auc_score(y_te, p_lr)))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf = lgb.LGBMClassifier(
                    n_estimators=80,
                    learning_rate=0.08,
                    num_leaves=15,
                    min_child_samples=10,
                    n_jobs=1,
                    verbose=-1,
                    random_state=42,
                )
                clf.fit(X_tr, y_tr)
                p_lgb = clf.predict_proba(X_te)[:, 1]
            aucs_lgb.append(float(roc_auc_score(y_te, p_lgb)))

        lr_m = float(np.mean(aucs_lr))
        lgb_m = float(np.mean(aucs_lgb))
        results[ptype] = {
            "n_eval_tables": len(aucs_lr),
            "logreg_auroc_mean": round(lr_m, 4),
            "logreg_auroc_std": round(float(np.std(aucs_lr)), 4),
            "lgbm_auroc_mean": round(lgb_m, 4),
            "lgbm_auroc_std": round(float(np.std(aucs_lgb)), 4),
            "delta_lgbm_minus_logreg": round(lgb_m - lr_m, 4),
        }
    return results


def run_prior_audit() -> Dict[str, Any]:
    print("Running 500-table zero-confounder prior calibration audit...", flush=True)
    fixed_audits = {}
    range_audits = {}
    naive_audits = {}

    for ptype, label in [
        ("mlp_scm", "Calibrated MLPPrior"),
        ("tree_scm", "Calibrated TreePrior"),
        ("hybrid_50_50", "Calibrated HybridPrior (50/50)"),
    ]:
        fixed_audits[ptype] = _audit_one_prior(
            label=f"{label} (A*=0.85)",
            cfg=PriorConfig(prior_type=ptype, fixed_bayes_acc=0.85, fixed_qy=0.50, calibrate=True),
            n_tables=500,
            seed=2026,
        )
        range_audits[ptype] = _audit_one_prior(
            label=f"{label} (A*~U[0.75,0.95])",
            cfg=PriorConfig(prior_type=ptype, calibrate=True),
            n_tables=500,
            seed=3036,
        )

    for ptype, label in [
        ("naive_mlp", "Uncalibrated Naive MLP Control"),
        ("naive_tree", "Uncalibrated Naive Tree Control"),
    ]:
        naive_audits[ptype] = _audit_one_prior(
            label=label,
            cfg=PriorConfig(prior_type=ptype, calibrate=False),
            n_tables=500,
            seed=4046,
        )

    sep_check = _classical_separability_check(n_tables=60, seed=777)

    # Hard zero-confounder parity assertions
    mlp_f = fixed_audits["mlp_scm"]
    tree_f = fixed_audits["tree_scm"]
    hyb_f = fixed_audits["hybrid_50_50"]
    mlp_r = range_audits["mlp_scm"]
    tree_r = range_audits["tree_scm"]

    assert abs(mlp_f["oracle_bayes_acc_mean"] - tree_f["oracle_bayes_acc_mean"]) < 0.005
    assert abs(mlp_f["class1_rate_mean"] - tree_f["class1_rate_mean"]) < 0.02
    assert mlp_f["collapse_rate_lt5pct"] == 0.0
    assert tree_f["collapse_rate_lt5pct"] == 0.0
    assert hyb_f["collapse_rate_lt5pct"] == 0.0
    assert abs(mlp_r["oracle_bayes_acc_mean"] - tree_r["oracle_bayes_acc_mean"]) < 0.005
    assert abs(mlp_r["class1_rate_mean"] - tree_r["class1_rate_mean"]) < 0.02
    assert mlp_r["collapse_rate_lt5pct"] == 0.0 and tree_r["collapse_rate_lt5pct"] == 0.0

    payload = {
        "fixed_A085": fixed_audits,
        "train_range_U075_095": range_audits,
        "uncalibrated_controls": naive_audits,
        "classical_separability": sep_check,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved prior audit -> {OUT_PATH}", flush=True)
    return payload


if __name__ == "__main__":
    res = run_prior_audit()
    print(json.dumps(res, indent=2))
