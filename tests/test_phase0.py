"""Phase 0 verification suite for TreePrior-nanoTabPFN (Door 22, 0 TabPFN API tokens)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nanotabpfn_tree.data_suite import (
    OPENML_CACHE_DIR,
    SUITE_28_SPECS,
    get_5fold_splits,
    load_openml_dataset,
    map_binary_target_from_train,
    preprocess_fold_linear,
    preprocess_fold_numeric,
)
from nanotabpfn_tree.model import (
    EXACT_NANO_TABPFN_PARAMS,
    NanoTabPFNClassifier,
    NanoTabPFNModel,
    count_parameters,
    verify_model_invariants,
)
from nanotabpfn_tree.probes import compute_attention_diagnostics
from nanotabpfn_tree.train import (
    TrainConfig,
    load_checkpoint_model,
    save_schedulefree_checkpoint,
    train_nanotabpfn,
)

ROOT = Path(__file__).resolve().parents[1]


def test_exact_356066_params_invariance_leakage_and_attention() -> None:
    stats = verify_model_invariants(seed=7)
    assert int(stats["n_params"]) == EXACT_NANO_TABPFN_PARAMS == 356_066
    assert stats["col_perm_diff"] < 1e-5
    assert stats["train_perm_diff"] < 1e-5
    assert stats["test_perm_diff"] < 1e-5
    assert stats["test_to_test_leak_diff"] == 0.0

    # Verify classifier wrapper + mechanistic attention probe API
    rng = np.random.default_rng(0)
    X_tr = rng.normal(size=(30, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_te = rng.normal(size=(10, 6)).astype(np.float32)
    clf = NanoTabPFNClassifier(model=NanoTabPFNModel(), device="cpu")
    diag = compute_attention_diagnostics(clf, X_tr, y_tr, X_te, informative_cols=[0, 1])
    assert "L1_feat_entropy_bits" in diag and "L3_dp_top5_mass" in diag
    assert 0.0 <= diag["L3_informative_feat_mass"] <= 1.0


def test_schedulefree_eval_checkpoint_save_load_parity(tmp_path: Path) -> None:
    cfg = TrainConfig(prior_type="tree_scm", steps=5, batch_size=8, seed=11, device="cpu")
    model, optimizer, summary = train_nanotabpfn(cfg, log_every=0)
    assert summary["n_params"] == EXACT_NANO_TABPFN_PARAMS

    ckpt_path = tmp_path / "sf_test.pt"
    # Confirm optimizer.train() -> save_schedulefree_checkpoint (eval) -> reload matches exactly
    model.train()
    optimizer.train()
    save_schedulefree_checkpoint(model, optimizer, ckpt_path, metadata={"tag": "parity"})
    # save_schedulefree_checkpoint restores training mode when called from training mode
    assert model.training

    # Compare in-memory eval weights against reloaded checkpoint weights
    # (eval -> train -> eval in Schedule-Free rounds by at most 1 float32 ULP ~1e-7)
    optimizer.eval()
    model.eval()
    loaded_model, meta = load_checkpoint_model(ckpt_path, device="cpu")
    assert meta["tag"] == "parity"
    assert count_parameters(loaded_model) == EXACT_NANO_TABPFN_PARAMS

    torch.manual_seed(99)
    x = torch.randn(2, 24, 6)
    y = torch.randint(0, 2, (2, 16)).float()
    with torch.no_grad():
        logits_mem = model((x, y), single_eval_pos=16)
        logits_disk = loaded_model((x, y), single_eval_pos=16)
    assert float((logits_mem - logits_disk).abs().max().item()) < 1e-6

    # Saving directly in eval mode must reload with exact 0.0 bit-level parity
    ckpt_eval = tmp_path / "sf_eval_exact.pt"
    save_schedulefree_checkpoint(model, optimizer, ckpt_eval, metadata={"tag": "exact"})
    loaded_exact, _ = load_checkpoint_model(ckpt_eval, device="cpu")
    with torch.no_grad():
        logits_exact = loaded_exact((x, y), single_eval_pos=16)
    assert float((logits_mem - logits_exact).abs().max().item()) == 0.0


def test_phase0_500_table_prior_calibration_audit() -> None:
    audit_path = ROOT / "results" / "eval" / "phase0_prior_audit.json"
    assert audit_path.exists(), "Run src/audit_priors.py first"
    data = json.loads(audit_path.read_text())

    for bucket in ("fixed_A085", "train_range_U075_095"):
        mlp = data[bucket]["mlp_scm"]
        tree = data[bucket]["tree_scm"]
        hyb = data[bucket]["hybrid_50_50"]
        assert mlp["n_tables"] == 500 and tree["n_tables"] == 500 and hyb["n_tables"] == 500
        assert abs(mlp["oracle_bayes_acc_mean"] - tree["oracle_bayes_acc_mean"]) < 0.005
        assert abs(mlp["class1_rate_mean"] - tree["class1_rate_mean"]) < 0.02
        assert mlp["collapse_rate_lt5pct"] == 0.0
        assert tree["collapse_rate_lt5pct"] == 0.0
        assert hyb["collapse_rate_lt5pct"] == 0.0
        assert mlp["max_bisection_abs_err"] < 1e-4
        assert tree["max_bisection_abs_err"] < 1e-4

    # Classical separability check: LightGBM must strongly beat LogReg on TreePrior
    sep = data["classical_separability"]
    assert sep["tree_scm"]["delta_lgbm_minus_logreg"] > 0.03
    assert sep["tree_scm"]["delta_lgbm_minus_logreg"] > sep["mlp_scm"]["delta_lgbm_minus_logreg"]


def test_phase0_openml_28_manifest_and_fold_hygiene() -> None:
    manifest_path = ROOT / "results" / "data_manifest" / "openml_28_manifest.json"
    assert manifest_path.exists(), "Run src/prepare_openml_suite.py first"
    manifest = json.loads(manifest_path.read_text())
    ds_list = manifest["datasets"]
    assert len(ds_list) == 28
    assert sum(1 for d in ds_list if d["regime"] == "A_tree") == 14
    assert sum(1 for d in ds_list if d["regime"] == "B_smooth") == 14

    for d in ds_list:
        assert 100 <= d["n_rows"] <= 5000, f"{d['name']} n_rows={d['n_rows']}"
        assert 4 <= d["n_features"] <= 20, f"{d['name']} n_features={d['n_features']}"
        assert 0.01 < d["minority_rate"] <= 0.50

    # When local OpenML cache is present, verify all 28 datasets preprocess with 0 NaNs & binary {0,1}
    if OPENML_CACHE_DIR.exists() and any(OPENML_CACHE_DIR.rglob("*.pq")):
        for spec in SUITE_28_SPECS:
            X_df, y_raw, meta = load_openml_dataset(spec)
            assert 100 <= meta["n_rows"] <= 5000
            assert 4 <= meta["n_features"] <= 20
            tr_idx, te_idx = get_5fold_splits(y_raw, seed=42)[0]
            y_tr, y_te = map_binary_target_from_train(y_raw.iloc[tr_idx], y_raw.iloc[te_idx])
            assert set(np.unique(y_tr).tolist()) == {0, 1}
            assert set(np.unique(y_te).tolist()).issubset({0, 1})
            X_tr_n, X_te_n = preprocess_fold_numeric(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            X_tr_l, X_te_l = preprocess_fold_linear(X_df.iloc[tr_idx], X_df.iloc[te_idx])
            assert np.isfinite(X_tr_n).all() and np.isfinite(X_te_n).all()
            assert np.isfinite(X_tr_l).all() and np.isfinite(X_te_l).all()


def test_phase0_smoke_test_and_zero_api_policy() -> None:
    smoke_path = ROOT / "results" / "eval" / "phase0_smoke_test.json"
    assert smoke_path.exists(), "Download phase0_smoke_test.json from Kaggle Cloud first"
    smoke = json.loads(smoke_path.read_text())
    parity = smoke["parity_25_steps"]
    assert parity["max_abs_loss_diff"] < 1e-2
    timing = smoke["timing_100_steps"]
    primary_key = "cuda_100" if "cuda_100" in timing else "cpu_100"
    assert timing[primary_key]["loss_tail10_mean"] < timing[primary_key]["loss_first"]

    # Enforce 0 TabPFN API token policy across all project Python files via AST inspection
    for folder in ("nanotabpfn_tree", "src", "kaggle_kernels", "tests"):
        base = ROOT / folder
        if not base.exists():
            continue
        for py in base.rglob("*.py"):
            tree = ast.parse(py.read_text(), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("tabpfn_client"), f"Forbidden import in {py}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert not mod.startswith("tabpfn_client"), f"Forbidden import in {py}"
