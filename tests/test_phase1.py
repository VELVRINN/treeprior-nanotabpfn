"""Phase 1 lightweight verification suite for TreePrior-nanoTabPFN (Door 22, 0 TabPFN API tokens)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from nanotabpfn_tree.model import (
    EXACT_NANO_TABPFN_PARAMS,
    NanoTabPFNClassifier,
    NanoTabPFNModel,
    count_parameters,
)
from nanotabpfn_tree.train import load_checkpoint_model

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"
EVAL_DIR = ROOT / "results" / "eval"

CANONICAL_CKPTS = [
    "mlp_prior_s0.pt",
    "tree_prior_s0.pt",
    "hybrid_50_50_s0.pt",
]


def test_canonical_seed0_checkpoints_load_and_size() -> None:
    total_bytes = 0
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(40, 8)).astype(np.float32)
    y_tr = (X_tr[:, 0] > 0).astype(int)
    X_te = rng.normal(size=(16, 8)).astype(np.float32)

    for fname in CANONICAL_CKPTS:
        p = WEIGHTS_DIR / fname
        assert p.exists(), f"Missing canonical checkpoint: {p}"
        sz = p.stat().st_size
        total_bytes += sz
        assert sz < 1_600_000, f"Checkpoint {fname} too large: {sz} bytes"

        model, meta = load_checkpoint_model(p, device="cpu")
        assert isinstance(model, NanoTabPFNModel)
        assert count_parameters(model) == EXACT_NANO_TABPFN_PARAMS
        assert meta.get("step") == 2500

        clf = NanoTabPFNClassifier(model=model, device="cpu")
        clf.fit(X_tr, y_tr)
        probs = clf.predict_proba(X_te)
        assert probs.shape == (16, 2)
        assert np.isfinite(probs).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    assert total_bytes < 5_000_000, f"3 canonical checkpoints total {total_bytes} >= 5 MB"


def test_phase1_training_summary_schema() -> None:
    p = EVAL_DIR / "phase1_training_summary.json"
    assert p.exists(), "Missing phase1_training_summary.json"
    data = json.loads(p.read_text())
    for key in ("mlp_prior", "tree_prior", "hybrid_50_50"):
        assert key in data
        runs = data[key]["runs"]
        assert len(runs) == 5
        assert [r["seed"] for r in runs] == [0, 1, 2, 3, 4]
        for r in runs:
            assert r["steps_main"] == 2500
            assert np.isfinite(r["loss_2500_ma100"])
            assert r["loss_2500_ma100"] < r["loss_first"]
    assert data["mlp_prior"]["breast_cancer_anchor"] is not None
    assert data["hybrid_50_50"]["runs"][0]["steps_total"] == 4000


def test_phase1_openml_28_anti_pseudoreplication_and_stats() -> None:
    p = EVAL_DIR / "phase1_openml_28.json"
    assert p.exists(), "Missing phase1_openml_28.json"
    data = json.loads(p.read_text())

    for track in ("matched_256", "full_train"):
        rows = data["tracks"][track]
        assert len(rows) == 28
        assert sum(1 for r in rows if r["regime"] == "A_tree") == 14
        assert sum(1 for r in rows if r["regime"] == "B_smooth") == 14

        summ = data["summary"][track]
        assert summ["auroc"]["full_28"]["n_datasets"] == 28
        assert summ["auroc"]["regime_a_14"]["n_datasets"] == 14
        assert summ["auroc"]["regime_b_14"]["n_datasets"] == 14
        assert summ["sensitivity_l2o"]["full_26_auroc"]["n_datasets"] == 26
        assert summ["sensitivity_pure_numeric"]["all_13_auroc"]["n_datasets"] == 13
        assert summ["spearman_dose_response"]["full_28"]["n"] == 28

        for contrast in ("tree_vs_mlp", "hybrid_vs_mlp", "hybrid_vs_tree"):
            c = summ["auroc"]["full_28"]["contrasts"][contrast]
            assert 0.0 <= c["p_raw"] <= c["p_holm"] <= 1.0
            rope5 = c["rope_005"]
            assert rope5["wins"] + rope5["ties"] + rope5["losses"] == 28
            assert np.isfinite(c["mean_diff"]) and np.isfinite(c["cohens_d"])


def test_phase1_five_mechanistic_probes_and_sprout_grids() -> None:
    p = EVAL_DIR / "phase1_mechanistic_probes.json"
    assert p.exists(), "Missing phase1_mechanistic_probes.json"
    data = json.loads(p.read_text())

    # Probe 1: 13 numeric datasets x 10 rotations
    p1 = data["probe1_haar_rotation"]["quantile_normal_10rot"]
    assert p1["n_datasets"] == 13 and p1["n_rotations"] == 10
    for m in ("mlp_prior", "tree_prior", "hybrid_50_50", "lgbm", "logreg"):
        assert np.isfinite(p1["summary"][m]["mean_delta_rot_drop"])

    # Probe 2: 19 in-envelope datasets + L1-L3 attention + 13-dataset Noise x Rotation collapse
    p2 = data["probe2_noise_and_attention"]
    assert p2["n_datasets_envelope"] == 19
    assert p2["noise_x_rotation_collapse"]["n_datasets"] == 13
    for pr in ("mlp_prior", "tree_prior", "hybrid_50_50"):
        for layer in ("L1", "L2", "L3"):
            rec = p2["layer_feature_attention_k5"][pr][layer]
            assert 0.0 < rec["info_prop"] <= 1.0
            assert rec["attn_ratio"] > 0.0

    # Probe 3: Smoothness + 80x80 Sprout grids + L3 row attribution
    p3 = data["probe3_smoothness_and_boundaries"]
    assert len(p3["gaussian_target_smoothing"]) == 5
    npz_path = EVAL_DIR / "phase1_sprout_grids.npz"
    assert npz_path.exists(), "Missing phase1_sprout_grids.npz"
    npz = np.load(npz_path)
    for pr in ("mlp_prior", "tree_prior", "hybrid_50_50"):
        for st in (0, 250, 1000, 2500):
            for ds in ("checker", "rot45", "moons"):
                g = npz[f"grid_{pr}_step{st}_{ds}"]
                assert g.shape == (80, 80) and np.isfinite(g).all()
        w = npz[f"l3_dp_attn_{pr}"]
        assert w.shape == (160,) and np.isclose(w.sum(), 1.0, atol=1e-4)

    # Probe 4: PriorFuse switching (2,500 & 4,000 steps)
    p4 = data["probe4_priorfuse_switching"]
    for dom in ("pure_mlp_tables", "pure_tree_tables"):
        for n_tr in ("10", "25", "50", "100", "140"):
            assert "specialist_regret_2500" in p4[dom][n_tr]
            assert "specialist_regret_4000_s0" in p4[dom][n_tr]

    # Probe 5: JSD & ensemble amortization
    p5 = data["probe5_jsd_and_ensemble"]
    assert np.isfinite(p5["matched_256"]["spearman_delta_tree_vs_jsd_diff"]["rho"])
