"""Curate, clean, stratify, and classically audit the 28-dataset OpenML suite (Phase 0).

Saves verified dataset metadata, deterministic 5-fold split checksums, Regime A vs B
statistical balance checks (Mann-Whitney p-values), and fold-isolated classical baselines
(LogisticRegression, MLPClassifier, RandomForestClassifier, LightGBM with 3-fold inner CV)
across BOTH:
  - Track 1 (`matched_256`): N_ctx = min(N_train, 256) matched to nanoTabPFN training context
  - Track 2 (`full_train`): full 4/5 N_train

Output: results/data_manifest/openml_28_manifest.json
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

from nanotabpfn_tree.data_suite import (
    SUITE_28_SPECS,
    get_5fold_splits,
    load_openml_dataset,
    map_binary_target_from_train,
    preprocess_fold_linear,
    preprocess_fold_numeric,
    stratified_context_subsample,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "data_manifest" / "openml_28_manifest.json"


def _inner_cv_select(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    candidates: List[Tuple[str, Any]],
    seed: int = 42,
) -> Any:
    """Select best model hyperparameters via 3-fold stratified inner CV on AUROC (strictly inside X_train)."""
    n_min_cls = int(min((y_tr == 0).sum(), (y_tr == 1).sum()))
    n_splits = min(3, n_min_cls)
    if n_splits < 2:
        return candidates[0][1]()

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    best_score = -1.0
    best_factory = candidates[0][1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _, factory in candidates:
            fold_scores = []
            for itr, iva in skf.split(X_tr, y_tr):
                if len(np.unique(y_tr[itr])) < 2 or len(np.unique(y_tr[iva])) < 2:
                    continue
                clf = factory()
                clf.fit(X_tr[itr], y_tr[itr])
                p = clf.predict_proba(X_tr[iva])[:, 1]
                fold_scores.append(float(roc_auc_score(y_tr[iva], p)))
            mean_s = float(np.mean(fold_scores)) if fold_scores else 0.5
            if mean_s > best_score:
                best_score = mean_s
                best_factory = factory

    return best_factory()


def _eval_classical_fold(
    X_tr_num: np.ndarray,
    X_te_num: np.ndarray,
    X_tr_lin: np.ndarray,
    X_te_lin: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    n_tr = len(y_tr)
    min_child = max(5, min(20, n_tr // 20))

    lr_cands = [
        (f"C={c}", lambda c=c: LogisticRegression(C=c, max_iter=1000, random_state=seed))
        for c in (0.05, 0.3, 1.0, 5.0)
    ]
    mlp_cands = [
        (
            f"h={h}_a={a}",
            lambda h=h, a=a: MLPClassifier(
                hidden_layer_sizes=h, alpha=a, max_iter=350, random_state=seed
            ),
        )
        for h in ((32,), (64, 32))
        for a in (1e-3, 1e-1)
    ]
    rf_cands = [
        (
            f"d={d}_msl={m}",
            lambda d=d, m=m: RandomForestClassifier(
                n_estimators=150, max_depth=d, min_samples_leaf=m, n_jobs=1, random_state=seed
            ),
        )
        for d in (None, 8)
        for m in (1, 3)
    ]
    lgb_cands = [
        (
            f"nl={nl}_lr={lr}",
            lambda nl=nl, lr=lr: lgb.LGBMClassifier(
                n_estimators=120,
                num_leaves=nl,
                learning_rate=lr,
                min_child_samples=min_child,
                n_jobs=1,
                verbose=-1,
                random_state=seed,
            ),
        )
        for nl in (7, 15, 31)
        for lr in (0.05, 0.1)
    ]

    metrics: Dict[str, Dict[str, float]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, cands, Xtr, Xte in [
            ("logreg", lr_cands, X_tr_lin, X_te_lin),
            ("mlp", mlp_cands, X_tr_lin, X_te_lin),
            ("rf", rf_cands, X_tr_num, X_te_num),
            ("lgbm", lgb_cands, X_tr_num, X_te_num),
        ]:
            clf = _inner_cv_select(Xtr, y_tr, cands, seed=seed)
            clf.fit(Xtr, y_tr)
            p = np.clip(clf.predict_proba(Xte)[:, 1], 1e-6, 1.0 - 1e-6)
            metrics[name] = {
                "auroc": float(roc_auc_score(y_te, p)),
                "log_loss": float(log_loss(y_te, p, labels=[0, 1])),
            }
    return metrics


def _summarize_track(fold_rows: List[Dict[str, Dict[str, float]]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for m in ("logreg", "mlp", "rf", "lgbm"):
        aucs = [r[m]["auroc"] for r in fold_rows]
        lls = [r[m]["log_loss"] for r in fold_rows]
        out[m] = {
            "auroc_mean": round(float(np.mean(aucs)), 4),
            "auroc_std": round(float(np.std(aucs)), 4),
            "log_loss_mean": round(float(np.mean(lls)), 4),
        }
    best_tree = max(out["lgbm"]["auroc_mean"], out["rf"]["auroc_mean"])
    best_smooth = max(out["logreg"]["auroc_mean"], out["mlp"]["auroc_mean"])
    out["best_tree_auroc"] = round(best_tree, 4)
    out["best_smooth_auroc"] = round(best_smooth, 4)
    out["delta_tree"] = round(best_tree - best_smooth, 4)
    return out


def run_openml_suite_prep() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"Curating & classically auditing {len(SUITE_28_SPECS)} OpenML datasets...", flush=True)
    datasets_out: List[Dict[str, Any]] = []

    for idx, spec in enumerate(SUITE_28_SPECS, start=1):
        t_ds = time.perf_counter()
        X_df, y_raw, meta = load_openml_dataset(spec)
        splits = get_5fold_splits(y_raw, seed=42)

        # Compact deterministic split signature
        sig_hasher = hashlib.sha256()
        for tr_i, te_i in splits:
            sig_hasher.update(tr_i.tobytes())
            sig_hasher.update(te_i.tobytes())
        meta["split_sha256_12"] = sig_hasher.hexdigest()[:12]

        matched_folds: List[Dict[str, Dict[str, float]]] = []
        full_folds: List[Dict[str, Dict[str, float]]] = []

        for f_idx, (tr_idx, te_idx) in enumerate(splits):
            X_tr_df = X_df.iloc[tr_idx]
            X_te_df = X_df.iloc[te_idx]
            y_tr, y_te = map_binary_target_from_train(y_raw.iloc[tr_idx], y_raw.iloc[te_idx])

            X_tr_num, X_te_num = preprocess_fold_numeric(X_tr_df, X_te_df)
            X_tr_lin, X_te_lin = preprocess_fold_linear(X_tr_df, X_te_df)

            # Track 2: Full N_train
            full_res = _eval_classical_fold(
                X_tr_num, X_te_num, X_tr_lin, X_te_lin, y_tr, y_te, seed=42 + f_idx
            )
            full_folds.append(full_res)

            # Track 1: Matched N_ctx = min(N_train, 256)
            if len(y_tr) > 256:
                # Subsample the exact same row indices for numeric and linear views
                idx_arr = np.arange(len(y_tr))
                sub_idx, y_tr_m = stratified_context_subsample(
                    idx_arr[:, None], y_tr, max_ctx=256, seed=42 + f_idx
                )
                sub_idx = sub_idx.ravel()
                matched_res = _eval_classical_fold(
                    X_tr_num[sub_idx],
                    X_te_num,
                    X_tr_lin[sub_idx],
                    X_te_lin,
                    y_tr_m,
                    y_te,
                    seed=42 + f_idx,
                )
            else:
                matched_res = full_res
            matched_folds.append(matched_res)

        meta["classical_matched_256"] = _summarize_track(matched_folds)
        meta["classical_full_train"] = _summarize_track(full_folds)
        datasets_out.append(meta)
        dt_ds = time.perf_counter() - t_ds
        print(
            f"  [{idx:2d}/28] {meta['regime']} | {meta['name']:32s} (id={meta['openml_id']:5d}) "
            f"n={meta['n_rows']:4d} d={meta['n_features']:2d} (cat={meta['n_cat']:2d}) "
            f"min={meta['minority_rate']:.2f} | "
            f"dTree@256={meta['classical_matched_256']['delta_tree']:+.4f} "
            f"dTree@full={meta['classical_full_train']['delta_tree']:+.4f} ({dt_ds:.1f}s)",
            flush=True,
        )

    reg_a = [d for d in datasets_out if d["regime"] == "A_tree"]
    reg_b = [d for d in datasets_out if d["regime"] == "B_smooth"]

    def _mwu(key: str, extractor=None) -> Dict[str, Any]:
        va = [extractor(d) if extractor else d[key] for d in reg_a]
        vb = [extractor(d) if extractor else d[key] for d in reg_b]
        stat, pval = mannwhitneyu(va, vb, alternative="two-sided")
        return {
            "regime_a_mean": round(float(np.mean(va)), 4),
            "regime_a_median": round(float(np.median(va)), 4),
            "regime_b_mean": round(float(np.mean(vb)), 4),
            "regime_b_median": round(float(np.median(vb)), 4),
            "mwu_u": round(float(stat), 2),
            "p_value": round(float(pval), 5),
        }

    balance_audit = {
        "n_datasets_total": len(datasets_out),
        "n_regime_a": len(reg_a),
        "n_regime_b": len(reg_b),
        "pure_numeric_count": {
            "total": sum(1 for d in datasets_out if d["is_pure_numeric"]),
            "regime_a": sum(1 for d in reg_a if d["is_pure_numeric"]),
            "regime_b": sum(1 for d in reg_b if d["is_pure_numeric"]),
        },
        "noise_envelope_d_le_10_count": {
            "total": sum(1 for d in datasets_out if d["in_noise_envelope_d_le_10"]),
            "regime_a": sum(1 for d in reg_a if d["in_noise_envelope_d_le_10"]),
            "regime_b": sum(1 for d in reg_b if d["in_noise_envelope_d_le_10"]),
        },
        "feature_count_balance": _mwu("n_features"),
        "minority_rate_balance": _mwu("minority_rate"),
        "sample_size_balance": _mwu("n_rows"),
        "empirical_delta_tree_matched_256": _mwu(
            "delta_tree_256", lambda d: d["classical_matched_256"]["delta_tree"]
        ),
        "empirical_delta_tree_full_train": _mwu(
            "delta_tree_full", lambda d: d["classical_full_train"]["delta_tree"]
        ),
        "regime_a_positive_delta_tree_256": sum(
            1 for d in reg_a if d["classical_matched_256"]["delta_tree"] > 0
        ),
        "regime_a_positive_delta_tree_full": sum(
            1 for d in reg_a if d["classical_full_train"]["delta_tree"] > 0
        ),
        "regime_b_positive_delta_tree_256": sum(
            1 for d in reg_b if d["classical_matched_256"]["delta_tree"] > 0
        ),
        "regime_b_positive_delta_tree_full": sum(
            1 for d in reg_b if d["classical_full_train"]["delta_tree"] > 0
        ),
    }

    payload = {
        "created_elapsed_s": round(time.perf_counter() - t0, 2),
        "balance_audit": balance_audit,
        "datasets": datasets_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved 28-dataset OpenML manifest -> {OUT_PATH} ({payload['created_elapsed_s']:.1f}s)", flush=True)
    return payload


if __name__ == "__main__":
    run_openml_suite_prep()
