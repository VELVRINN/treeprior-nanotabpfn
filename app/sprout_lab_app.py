"""Sprout's Prior Forge — Interactive Zero-Key Dashboard for Door 22 (TreePrior-nanoTabPFN).

Runs 100% offline with zero API keys, zero raw OpenML cache reads, and live <50 ms CPU
inference on our 3 tracked 356,066-parameter checkpoints (`weights/*_s0.pt`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from sklearn.datasets import make_moons
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nanotabpfn_tree.model import NanoTabPFNClassifier, NanoTabPFNModel, count_parameters
from nanotabpfn_tree.train import load_checkpoint_model

BG = "#0B1220"
PANEL = "#111C33"
GRID = "#22314F"
SPINE = "#334155"
TXT = "#F8FAFC"
MUTED = "#CBD5E1"
C_MLP = "#38BDF8"
C_TREE = "#10B981"
C_HYB = "#F59E0B"
C_CORAL = "#F43F5E"
C_VIOLET = "#A78BFA"
C_SLATE = "#94A3B8"

PROB_CMAP = LinearSegmentedColormap.from_list(
    "sprout_prob_app", ["#0C4A6E", "#0284C7", "#1E293B", "#F43F5E", "#9F1239"]
)

PRIORS_META = [
    ("mlp_prior", "MLPPrior (Smooth)", C_MLP, "weights/mlp_prior_s0.pt"),
    ("tree_prior", "TreePrior (Oblivious)", C_TREE, "weights/tree_prior_s0.pt"),
    ("hybrid_50_50", "HybridPrior (50/50)", C_HYB, "weights/hybrid_50_50_s0.pt"),
]


@st.cache_resource
def load_canonical_models() -> Dict[str, NanoTabPFNModel]:
    models: Dict[str, NanoTabPFNModel] = {}
    for key, _, _, rel in PRIORS_META:
        m, _ = load_checkpoint_model(ROOT / rel, device="cpu")
        models[key] = m
    return models


@st.cache_data
def load_cached_results() -> Dict[str, object]:
    eval_dir = ROOT / "results" / "eval"
    npz = np.load(eval_dir / "phase1_sprout_grids.npz")
    return {
        "audit": json.loads((eval_dir / "phase0_prior_audit.json").read_text()),
        "train": json.loads((eval_dir / "phase1_training_summary.json").read_text()),
        "openml": json.loads((eval_dir / "phase1_openml_28.json").read_text()),
        "probes": json.loads((eval_dir / "phase1_mechanistic_probes.json").read_text()),
        "smoke": json.loads((eval_dir / "phase0_smoke_test.json").read_text()),
        "npz": {k: npz[k] for k in npz.files},
    }


def _axis_energy(grid: np.ndarray) -> float:
    gy, gx = np.gradient(grid)
    return float(np.mean(np.maximum(np.abs(gx), np.abs(gy)) ** 2) / (np.mean(gx ** 2 + gy ** 2) + 1e-12))


def _make_toy_dataset(
    geom: str,
    n_train: int,
    noise_level: float,
    k_noise: int,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    rng = np.random.default_rng(seed)
    n_test = 60
    n_tot = n_train + n_test

    if geom == "1D Step Function":
        x = rng.uniform(-2.0, 2.0, size=(n_tot, 1)).astype(np.float32)
        p = 1.0 / (1.0 + np.exp(-10.0 * x[:, 0])) if noise_level > 0 else (x[:, 0] > 0.0).astype(np.float32)
        y = (x[:, 0] > 0.0).astype(np.int64)
        if noise_level > 0:
            flip = rng.random(n_tot) < noise_level
            y = np.where(flip, 1 - y, y)
        if k_noise > 0:
            x = np.concatenate([x, rng.standard_normal((n_tot, k_noise)).astype(np.float32)], axis=1)
        return x[:n_train], y[:n_train], x[n_train:], y[n_train:], True

    if geom == "Axis-Aligned Checkerboard":
        x = rng.uniform(-1.5, 1.5, size=(n_tot, 2)).astype(np.float32)
        y = ((x[:, 0] > 0.0) ^ (x[:, 1] > 0.0)).astype(np.int64)
    elif geom == "45°-Rotated Checkerboard":
        x = rng.uniform(-1.5, 1.5, size=(n_tot, 2)).astype(np.float32)
        th = math.pi / 4.0
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float32)
        xr = x @ R
        y = ((xr[:, 0] > 0.0) ^ (xr[:, 1] > 0.0)).astype(np.int64)
    elif geom == "Smooth Two Moons":
        xm, ym = make_moons(n_samples=n_tot, noise=max(0.05, noise_level + 0.10), random_state=seed)
        x = ((xm - xm.mean(axis=0)) / (xm.std(axis=0) + 1e-8)).astype(np.float32)
        y = ym.astype(np.int64)
    else:  # Axis-Aligned Rules
        x = rng.uniform(-1.5, 1.5, size=(n_tot, 2)).astype(np.float32)
        y = (((x[:, 0] > -0.4) & (x[:, 0] < 0.7) & (x[:, 1] > -0.3)) | (x[:, 1] < -0.9)).astype(np.int64)

    if noise_level > 0 and geom != "Smooth Two Moons":
        flip = rng.random(n_tot) < noise_level
        y = np.where(flip, 1 - y, y)
    # Guarantee both classes exist in train & test
    if len(np.unique(y[:n_train])) < 2:
        y[0] = 1 - y[0]
    if len(np.unique(y[n_train:])) < 2:
        y[n_train] = 1 - y[n_train]

    if k_noise > 0:
        x = np.concatenate([x, rng.standard_normal((n_tot, k_noise)).astype(np.float32)], axis=1)
    return x[:n_train], y[:n_train], x[n_train:], y[n_train:], False


def _render_live_forge(models: Dict[str, NanoTabPFNModel], data: Dict[str, object]) -> None:
    st.subheader("Live 2D Prior Forge — Real CPU Inference on Tracked 356,066-Param Checkpoints")
    st.caption(
        "Every slider update runs live PyTorch forward passes (`< 50 ms` on CPU) on our exact tracked "
        "`weights/mlp_prior_s0.pt`, `weights/tree_prior_s0.pt`, and `weights/hybrid_50_50_s0.pt` weights."
    )

    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.0])
    geom = c1.selectbox(
        "Toy Geometry",
        [
            "Axis-Aligned Checkerboard",
            "45°-Rotated Checkerboard",
            "Smooth Two Moons",
            "Axis-Aligned Rules",
            "1D Step Function",
        ],
        key="forge_geom",
    )
    n_train = c2.slider("Context Rows (n_train)", 20, 120, 80, step=10, key="forge_ntrain")
    noise_lvl = c3.slider("Label / Boundary Noise", 0.0, 0.30, 0.05, step=0.05, key="forge_noise")
    k_noise = c4.slider("Live Gaussian Noise Cols (k)", 0, 4, 0, step=1, key="forge_knoise")

    X_tr, y_tr, X_te, y_te, is_1d = _make_toy_dataset(geom, n_train, noise_lvl, k_noise, seed=42)

    q_col1, q_col2 = st.columns(2)
    qx = q_col1.slider("Layer-3 Attention Query X", -1.4, 1.4, 0.65, step=0.05, key="forge_qx", disabled=is_1d)
    qy = q_col2.slider("Layer-3 Attention Query Y", -1.4, 1.4, 0.65, step=0.05, key="forge_qy", disabled=is_1d)

    t0 = time.perf_counter()
    res_cards = []
    if is_1d:
        xg = np.linspace(-2.0, 2.0, 160, dtype=np.float32)[:, None]
        if k_noise > 0:
            xg_in = np.concatenate([xg, np.zeros((len(xg), k_noise), dtype=np.float32)], axis=1)
        else:
            xg_in = xg
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), facecolor=BG)
        for ax, (key, title, accent, _) in zip(axes, PRIORS_META):
            ax.set_facecolor(PANEL)
            clf = NanoTabPFNClassifier(model=models[key], device="cpu")
            clf.fit(X_tr, y_tr)
            p_te = clf.predict_proba(X_te)[:, 1]
            p_g = clf.predict_proba(xg_in)[:, 1]
            auc = float(roc_auc_score(y_te, p_te))
            slope = float(np.max(np.abs(np.gradient(p_g, float(xg[1, 0] - xg[0, 0])))))
            res_cards.append((title, auc, slope))
            ax.plot(xg[:, 0], p_g, color=accent, linewidth=2.6, label="P(Y=1 | x)")
            ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.1)
            ax.scatter(X_tr[:, 0], y_tr, s=16, c="#E2E8F0", alpha=0.55)
            ax.set_ylim(-0.08, 1.08)
            ax.set_title(f"{title}\nAUROC={auc:.3f} · Max Slope={slope:.2f}", color=accent, fontsize=9.8, fontweight="bold")
            ax.tick_params(colors=MUTED, labelsize=8)
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        grid_n = 30
        gx = np.linspace(-1.7, 1.7, grid_n, dtype=np.float32)
        gy = np.linspace(-1.7, 1.7, grid_n, dtype=np.float32)
        xx, yy = np.meshgrid(gx, gy)
        gxy = np.stack([xx.ravel(), yy.ravel()], axis=1)
        if k_noise > 0:
            gxy_in = np.concatenate([gxy, np.zeros((len(gxy), k_noise), dtype=np.float32)], axis=1)
            q_in = np.concatenate([np.array([[qx, qy]], dtype=np.float32), np.zeros((1, k_noise), dtype=np.float32)], axis=1)
        else:
            gxy_in = gxy
            q_in = np.array([[qx, qy]], dtype=np.float32)

        fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), facecolor=BG)
        extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]
        m0, m1 = y_tr == 0, y_tr == 1

        for c_idx, (key, title, accent, _) in enumerate(PRIORS_META):
            clf = NanoTabPFNClassifier(model=models[key], device="cpu", batch_test_size=512)
            clf.fit(X_tr, y_tr)
            p_te = clf.predict_proba(X_te)[:, 1]
            p_g = clf.predict_proba(gxy_in)[:, 1].reshape(grid_n, grid_n)
            _, attns = clf.predict_proba(q_in, return_attention=True, average_heads=True)
            w_l3 = attns[2][1][0, -1, n_train, :].cpu().numpy()
            w_l3 = w_l3 / max(float(w_l3.sum()), 1e-9)

            auc = float(roc_auc_score(y_te, p_te))
            ae = _axis_energy(p_g)
            res_cards.append((title, auc, ae))

            # Row 1: Probability surface
            ax_top = axes[0, c_idx]
            ax_top.set_facecolor(PANEL)
            ax_top.imshow(p_g, origin="lower", extent=extent, cmap=PROB_CMAP, vmin=0.05, vmax=0.95, aspect="auto")
            ax_top.contour(gx, gy, p_g, levels=[0.5], colors=["#F8FAFC"], linewidths=1.3, linestyles="--")
            ax_top.scatter(X_tr[m0, 0], X_tr[m0, 1], s=14, c="#7DD3FC", edgecolors=BG, linewidths=0.35)
            ax_top.scatter(X_tr[m1, 0], X_tr[m1, 1], s=14, c="#FDA4AF", edgecolors=BG, linewidths=0.35)
            ax_top.set_title(f"{title}\nLive AUROC={auc:.3f} · Axis Energy={ae:.3f}", color=accent, fontsize=9.8, fontweight="bold")
            ax_top.set_xticks([])
            ax_top.set_yticks([])
            for sp in ax_top.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(1.5)

            # Row 2: Live Layer-3 Datapoint Attention
            ax_bot = axes[1, c_idx]
            ax_bot.set_facecolor("#0D172A")
            ax_bot.axhline(0.0, color="#64748B", linestyle=":", linewidth=0.9)
            ax_bot.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9)
            w_norm = w_l3 / max(float(w_l3.max()), 1e-9)
            ax_bot.scatter(
                X_tr[:, 0],
                X_tr[:, 1],
                s=18.0 + 220.0 * (w_norm ** 1.15),
                c=w_l3,
                cmap="inferno",
                edgecolors="#E2E8F0",
                linewidths=0.35,
            )
            ax_bot.scatter([qx], [qy], marker="*", s=220, c="#FDE047", edgecolors=BG, linewidths=0.9, zorder=5)
            ax_bot.set_xlim(extent[0], extent[1])
            ax_bot.set_ylim(extent[2], extent[3])
            same_q = ((X_tr[:, 0] > 0) == (qx > 0)) & ((X_tr[:, 1] > 0) == (qy > 0))
            ax_bot.set_title(f"Live Layer-3 Attention · Same-Quadrant Mass: {w_l3[same_q].sum()*100:.1f}%", color=MUTED, fontsize=9.0)
            ax_bot.set_xticks([])
            ax_bot.set_yticks([])
            for sp in ax_bot.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(1.2)

        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    st.caption(f"Live 3-model PyTorch CPU forward + Layer-3 attention + plot completed in `{elapsed_ms:.0f} ms` (`356,066` params each).")

    st.divider()
    st.subheader("Pretraining Evolution Replay (`Step 0 → 250 → 1,000 → 2,500`)")
    e_c1, e_c2 = st.columns(2)
    evo_step = e_c1.select_slider("Pretraining Step Snapshot", options=[0, 250, 1000, 2500], value=2500, key="evo_step")
    evo_ds = e_c2.radio(
        "Cached 80×80 Evolution Surface",
        ["Axis-Aligned Checkerboard", "45°-Rotated Checkerboard", "Smooth Two Moons"],
        horizontal=True,
        key="evo_ds",
    )
    dkey_map = {"Axis-Aligned Checkerboard": "checker", "45°-Rotated Checkerboard": "rot45", "Smooth Two Moons": "moons"}
    dkey = dkey_map[evo_ds]
    npz = data["npz"]
    gx80, gy80 = npz["grid_x"], npz["grid_y"]
    Xd, yd = npz[f"{dkey}_X"], npz[f"{dkey}_y"]
    ext80 = [float(gx80[0]), float(gx80[-1]), float(gy80[0]), float(gy80[-1])]

    fig2, axes2 = plt.subplots(1, 3, figsize=(13.2, 3.8), facecolor=BG)
    for ax, (key, title, accent, _) in zip(axes2, PRIORS_META):
        g = npz[f"grid_{key}_step{evo_step}_{dkey}"]
        ax.imshow(g, origin="lower", extent=ext80, cmap=PROB_CMAP, vmin=0.05, vmax=0.95, aspect="auto")
        ax.contour(gx80, gy80, g, levels=[0.5], colors=["#F8FAFC"], linewidths=1.3, linestyles="--")
        ax.scatter(Xd[yd == 0, 0], Xd[yd == 0, 1], s=10, c="#7DD3FC", edgecolors=BG, linewidths=0.3, alpha=0.8)
        ax.scatter(Xd[yd == 1, 0], Xd[yd == 1, 1], s=10, c="#FDA4AF", edgecolors=BG, linewidths=0.3, alpha=0.8)
        ax.set_title(f"{title} @ Step {evo_step:,}\nAxis Energy: {_axis_energy(g):.3f}", color=accent, fontsize=9.6, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.5)
    fig2.tight_layout()
    st.pyplot(fig2, width="stretch")
    plt.close(fig2)


def _render_causal_smoking_gun(data: Dict[str, object]) -> None:
    probes = data["probes"]
    p1 = probes["probe1_haar_rotation"]
    p2 = probes["probe2_noise_and_attention"]

    st.subheader("The Causal Smoking Gun: Noise Immunity, Layer 1–3 Feature Gating & Rotation Collapse")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tree vs. MLP Retention (k=10)", "+1.71 pp", "p = 0.0004 (19 tables)")
    m2.metric("TreePrior Layer-2 Attention Ratio", "4.64×", "vs. 1.02× MLPPrior")
    m3.metric("Noise × Rotation Causal Collapse", "−2.48 pp", "d = 1.49, p = 0.00073")
    m4.metric("Collapse Consistency (13 Numeric)", "11W / 2T / 0L", "Zero reversals")

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        k_sel = st.select_slider("Inspect Appended Noise Columns (k)", options=[0, 2, 5, 10], value=10, key="noise_k")
        row = p2["noise_degradation_curve"][str(k_sel)]
        df_k = pd.DataFrame(
            [
                {
                    "Model": lbl,
                    "Mean AUROC": row[key]["auroc_mean"],
                    "Δ vs. Clean (pp)": round(row[key]["degradation_mean"] * 100.0, 2),
                }
                for key, lbl in [
                    ("mlp_prior", "MLPPrior"),
                    ("tree_prior", "TreePrior"),
                    ("hybrid_50_50", "HybridPrior (50/50)"),
                    ("lgbm", "LightGBM"),
                    ("logreg", "Logistic Regression"),
                ]
            ]
        )
        st.dataframe(df_k, width="stretch", hide_index=True)
        if k_sel > 0:
            rt = row["tree_vs_mlp_retention"]
            rh = row["hybrid_vs_mlp_retention"]
            st.info(
                f"At `k = {k_sel}`: **TreePrior − MLPPrior retention = `{rt['mean_diff']*100:+.2f} pp` (`p = {rt['p_raw']:.4f}`)**; "
                f"**HybridPrior − MLPPrior = `{rh['mean_diff']*100:+.2f} pp` (`p = {rh['p_raw']:.4f}`)**."
            )

    with c2:
        layer_sel = st.radio("Hu & Ghelichi Feature Attention Layer (`k=5`)", ["L1", "L2", "L3"], index=1, horizontal=True, key="attn_layer")
        attn = p2["layer_feature_attention_k5"]
        df_a = pd.DataFrame(
            [
                {
                    "Prior": title,
                    "Info Mass": f"{attn[key][layer_sel]['info_prop']*100:.1f}%",
                    "Info/Noise Ratio": f"{attn[key][layer_sel]['attn_ratio']:.3f}×",
                    "KL₁ (vs Unif)": round(attn[key][layer_sel]["kl1"], 4),
                    "KL₂ (vs Oracle)": round(attn[key][layer_sel]["kl2"], 3),
                }
                for key, title, _, _ in PRIORS_META
            ]
        )
        st.dataframe(df_a, width="stretch", hide_index=True)
        fig, ax = plt.subplots(figsize=(6.2, 2.8), facecolor=BG)
        ax.set_facecolor(PANEL)
        ratios = [attn[key][layer_sel]["attn_ratio"] for key, _, _, _ in PRIORS_META]
        cols = [c for _, _, c, _ in PRIORS_META]
        lbls = ["MLP", "Tree", "Hybrid"]
        bars = ax.bar(lbls, ratios, color=cols, width=0.52)
        ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}×", ha="center", color=TXT, fontsize=9, fontweight="bold")
        ax.set_ylim(0, max(ratios) * 1.25 + 0.3)
        ax.set_ylabel("Info / Noise Ratio", color=MUTED, fontsize=8.8)
        ax.set_title(f"{layer_sel} Feature Attention Ratio (k = 5)", color=TXT, fontsize=9.8, fontweight="bold")
        ax.tick_params(colors=MUTED)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.divider()
    st.markdown("#### Orthogonal Haar Rotation (`13` Purely Numeric Datasets) & Noise × Rotation Collapse")
    rot_mode = st.radio(
        "Rotation Probe View",
        ["Noise × Rotation Causal Collapse (k=5 + Haar Q)", "Clean Haar Rotation (Quantile-Normal, 10 Q)", "Clean Haar Rotation (StandardScaler, 5 Q)"],
        horizontal=True,
        key="rot_mode",
    )
    if rot_mode.startswith("Noise"):
        col_d = p2["noise_x_rotation_collapse"]
        rows = []
        for r in col_d["per_dataset"]:
            u_tm = r["unrot_k5"]["tree_prior"] - r["unrot_k5"]["mlp_prior"]
            r_tm = r["rot_k5"]["tree_prior"] - r["rot_k5"]["mlp_prior"]
            rows.append(
                {
                    "Dataset": r["name"],
                    "Unrot Tree": round(r["unrot_k5"]["tree_prior"], 4),
                    "Unrot MLP": round(r["unrot_k5"]["mlp_prior"], 4),
                    "Rot Tree": round(r["rot_k5"]["tree_prior"], 4),
                    "Rot MLP": round(r["rot_k5"]["mlp_prior"], 4),
                    "Collapse Δ(T−M)": round(r_tm - u_tm, 4),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        sub_k = "quantile_normal_10rot" if "Quantile" in rot_mode else "standard_scaler_5rot"
        summ = p1[sub_k]["summary"]
        df_r = pd.DataFrame(
            [
                {
                    "Model": m,
                    "Orig AUROC": v["mean_orig_auroc"],
                    "Rotated AUROC": v["mean_rot_auroc"],
                    "Mean Drop Δ_rot": round(v["mean_delta_rot_drop"], 4),
                    "Rotation Std": round(v["mean_rot_std"], 4),
                }
                for m, v in summ.items()
            ]
        )
        st.dataframe(df_r, width="stretch", hide_index=True)


def _render_priorfuse_and_openml(data: Dict[str, object]) -> None:
    probes = data["probes"]
    openml = data["openml"]

    st.subheader("PriorFuse In-Context Geometry Switching & 28-Dataset Real OpenML Explorer")
    p4 = probes["probe4_priorfuse_switching"]
    pf_c1, pf_c2 = st.columns([1.0, 1.4])
    with pf_c1:
        pf_dom = st.radio("Held-Out Domain (`200` tables)", ["pure_tree_tables", "pure_mlp_tables"], horizontal=True, key="pf_dom")
        pf_steps = st.radio("Hybrid Training Budget", ["2,500 steps (5-seed mean)", "4,000 steps (Seed 0)"], horizontal=True, key="pf_steps")
        dom_d = p4[pf_dom]
        ns = [10, 25, 50, 100, 140]
        use_4k = pf_steps.startswith("4,000")
        df_pf = pd.DataFrame(
            [
                {
                    "n_train": n,
                    "MLP LL": dom_d[str(n)]["mlp_log_loss"],
                    "Tree LL": dom_d[str(n)]["tree_log_loss"],
                    "Hybrid LL": dom_d[str(n)]["hybrid_4000_s0_log_loss" if use_4k else "hybrid_2500_log_loss"],
                    "Regret": dom_d[str(n)]["specialist_regret_4000_s0" if use_4k else "specialist_regret_2500"],
                    "KL→Tree": dom_d[str(n)]["kl_hyb4000_to_tree_bits" if use_4k else "kl_hyb2500_to_tree_bits"],
                    "KL→MLP": dom_d[str(n)]["kl_hyb4000_to_mlp_bits" if use_4k else "kl_hyb2500_to_mlp_bits"],
                }
                for n in ns
            ]
        )
        st.dataframe(df_pf, width="stretch", hide_index=True)

    with pf_c2:
        fig, ax = plt.subplots(figsize=(7.6, 3.4), facecolor=BG)
        ax.set_facecolor(PANEL)
        kl_t = [dom_d[str(n)]["kl_hyb4000_to_tree_bits" if use_4k else "kl_hyb2500_to_tree_bits"] for n in ns]
        kl_m = [dom_d[str(n)]["kl_hyb4000_to_mlp_bits" if use_4k else "kl_hyb2500_to_mlp_bits"] for n in ns]
        ax.plot(ns, kl_t, marker="s", color=C_TREE, lw=2.4, label="KL(Hybrid ∥ TreePrior)")
        ax.plot(ns, kl_m, marker="o", color=C_MLP, lw=2.4, label="KL(Hybrid ∥ MLPPrior)")
        ax.set_xticks(ns)
        ax.set_xlabel("In-Context Training Rows (n_train)", color=MUTED)
        ax.set_ylabel("KL Divergence (bits)", color=MUTED)
        ax.set_title(f"{pf_dom} — {pf_steps}", color=TXT, fontweight="bold")
        ax.legend(facecolor=BG, edgecolor=SPINE, labelcolor=TXT, fontsize=8.5)
        ax.tick_params(colors=MUTED)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.divider()
    st.markdown("#### 28-Dataset Real OpenML Benchmark Scorecard (Dataset-Level Paired Evaluation)")
    oc1, oc2, oc3 = st.columns(3)
    track = oc1.selectbox("Evaluation Track", ["matched_256", "full_train"], key="om_track")
    subset = oc2.selectbox(
        "Dataset Slice",
        ["All 28 Datasets", "Regime A — Tree-Favored (14)", "Regime B — Smooth/Linear (14)", "Leave-Two-Out (26)", "Purely Numeric n_cat=0 (13)"],
        key="om_subset",
    )
    query = oc3.text_input("Filter Dataset Name", "", key="om_search").strip().lower()

    rows = openml["tracks"][track]
    if subset.startswith("Regime A"):
        rows = [r for r in rows if r["regime"] == "A_tree"]
    elif subset.startswith("Regime B"):
        rows = [r for r in rows if r["regime"] == "B_smooth"]
    elif subset.startswith("Leave-Two-Out"):
        rows = [r for r in rows if not r["l2o_sensitivity_flag"]]
    elif subset.startswith("Purely Numeric"):
        rows = [r for r in rows if r["is_pure_numeric"]]
    if query:
        rows = [r for r in rows if query in r["name"].lower()]

    summ = openml["summary"][track]
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Full 28 5-Seed Ens (Hybrid)", f"{summ['ens5_auroc']['full_28']['means']['hybrid_50_50']:.4f}", f"vs MLP {summ['ens5_auroc']['full_28']['means']['mlp_prior']:.4f}")
    b2.metric("Regime B Tree−MLP Tax", f"{summ['auroc']['regime_b_14']['contrasts']['tree_vs_mlp']['mean_diff']*100:+.2f} pp", f"p_holm = {summ['auroc']['regime_b_14']['contrasts']['tree_vs_mlp']['p_holm']:.4f}")
    b3.metric("Regime B Hybrid−Tree Recovery", f"{summ['auroc']['regime_b_14']['contrasts']['hybrid_vs_tree']['mean_diff']*100:+.2f} pp", f"p_holm = {summ['auroc']['regime_b_14']['contrasts']['hybrid_vs_tree']['p_holm']:.4f}")
    b4.metric("Regime A Tree−MLP (Clean)", f"{summ['auroc']['regime_a_14']['contrasts']['tree_vs_mlp']['mean_diff']*100:+.2f} pp", f"p = {summ['auroc']['regime_a_14']['contrasts']['tree_vs_mlp']['p_raw']:.3f} (n.s.)")

    df_om = pd.DataFrame(
        [
            {
                "Dataset": r["name"],
                "Regime": r["regime"],
                "n": r["n_rows"],
                "d": r["n_features"],
                "Δ_tree": r["classical_delta_tree"],
                "MLP AUROC": r["priors"]["mlp_prior"]["auroc_mean"],
                "Tree AUROC": r["priors"]["tree_prior"]["auroc_mean"],
                "Hybrid AUROC": r["priors"]["hybrid_50_50"]["auroc_mean"],
                "Tree−MLP": round(r["priors"]["tree_prior"]["auroc_mean"] - r["priors"]["mlp_prior"]["auroc_mean"], 4),
                "Hyb Ens5": r["priors"]["hybrid_50_50"]["ens5_auroc"],
                "Hyb BSS": r["priors"]["hybrid_50_50"]["bss_mean"],
                "Hyb ACE": r["priors"]["hybrid_50_50"]["ace_mean"],
                "Hyb JSD (mb)": round(r["priors"]["hybrid_50_50"]["jsd_5seed_bits"] * 1000.0, 2),
            }
            for r in rows
        ]
    )
    st.dataframe(df_om, width="stretch", hide_index=True)


def _render_audit_and_falsification(data: Dict[str, object]) -> None:
    audit = data["audit"]
    smoke = data["smoke"]

    st.subheader("Zero-Confounder Audit, Shared Weights & Honest Falsification Matrix")
    bucket = st.radio(
        "500-Table Calibration Audit Slice",
        ["Calibrated Fixed A* = 0.85", "Calibrated Training Range U[0.75, 0.95]", "Uncalibrated Naive Control (Trap)"],
        horizontal=True,
        key="audit_bucket",
    )
    bmap = {
        "Calibrated Fixed A* = 0.85": "fixed_A085",
        "Calibrated Training Range U[0.75, 0.95]": "train_range_U075_095",
        "Uncalibrated Naive Control (Trap)": "uncalibrated_controls",
    }
    rows = []
    for v in audit[bmap[bucket]].values():
        rows.append(
            {
                "Prior": v["label"],
                "Oracle Bayes Acc": f"{v['oracle_bayes_acc_mean']:.5f} ± {v['oracle_bayes_acc_std']:.5f}",
                "Class-1 Rate": f"{v['class1_rate_mean']:.4f} ± {v['class1_rate_std']:.4f}",
                "Entropy (bits)": f"{v['cond_entropy_bits_mean']:.4f}",
                "Collapse (<5%)": f"{v['collapse_rate_lt5pct']*100:.1f}%",
                "1-Class Train": v["train_single_class_count"],
                "Batches/s (B=32)": v["batches_per_sec_b32"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Load Our Shared `356,066`-Param Checkpoints (`4.14 MB` Total)")
        st.code(
            """from nanotabpfn_tree.model import NanoTabPFNClassifier

clf = NanoTabPFNClassifier.from_checkpoint("weights/hybrid_50_50_s0.pt")
clf.fit(X_train, y_train)          # < 50 ms CPU, zero gradient updates
probs = clf.predict_proba(X_test)  # shape (N_test, 2)
probs, attns = clf.predict_proba(X_test, return_attention=True)
""",
            language="python",
        )
    with c2:
        st.markdown("#### Reproducible Training Budgets (`0` TabPFN API Credits)")
        t_gpu = smoke["timing_100_steps"]["cuda_100"]["mean_projection"]
        t_cpu = smoke["timing_100_steps"]["cpu_100"]["mean_projection"]
        st.dataframe(
            pd.DataFrame(
                [
                    {"Config": "Kaggle/Colab Tesla T4 (1× GPU)", "ms/step": t_gpu["ms_per_step"], "1,500 Steps": f"{t_gpu['fast_1500_steps_min']} min", "2,500 Steps": f"{t_gpu['full_2500_steps_min']} min"},
                    {"Config": "Kaggle 2× T4 (5 seeds parallel)", "ms/step": "214–266", "1,500 Steps": "~2.6 min (F=5)", "2,500 Steps": "~30 min (5 seeds)"},
                    {"Config": "Cloud CPU (fp32 reference)", "ms/step": t_cpu["ms_per_step"], "1,500 Steps": f"{t_cpu['fast_1500_steps_min']} min", "2,500 Steps": f"{t_cpu['full_2500_steps_min']} min"},
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Honest Master Falsification Matrix")
    st.dataframe(
        pd.DataFrame(
            [
                {"Hypothesis": "H1: TreePrior builds noise-gating attention circuit", "Evidence": "k=10 retention +1.71 pp (p=0.0004); Layer-2 ratio 4.64× vs 1.02×", "Verdict": "CONFIRMED"},
                {"Hypothesis": "H2: Noise immunity causally requires axis alignment", "Evidence": "Noise×Rotation flips Tree−MLP +0.64 → −1.84 pp (d=1.49, p=0.00073, 11/13)", "Verdict": "CONFIRMED"},
                {"Hypothesis": "H3: TreePrior reshapes Layer-3 datapoint attention", "Evidence": "Checker Q1 focus 86.8% vs 55.1%; 45° stairsteps +0.145; monotonic smoothing", "Verdict": "CONFIRMED"},
                {"Hypothesis": "H4: HybridPrior switches geometry in-context (PriorFuse)", "Evidence": "KL crossover n=50→100 on Tree; 4k regret −0.0207 (MLP) & −0.0013 (Tree)", "Verdict": "CONFIRMED"},
                {"Hypothesis": "H5: Pure TreePrior pays a real smooth-regime tax", "Evidence": "Regime B −1.15 pp (p_holm=0.017); Hybrid recovers +0.97 pp (p_holm=0.007)", "Verdict": "CONFIRMED"},
                {"Hypothesis": "H6: Pure TreePrior beats MLP on clean Regime A alone", "Evidence": "+0.49 pp (p=0.54, n.s.); L2O +0.89 pp; Spearman ρ=+0.13 (p=0.50)", "Verdict": "FALSIFIED / NUANCED"},
            ]
        ),
        width="stretch",
        hide_index=True,
    )


def main() -> None:
    st.set_page_config(page_title="Sprout's Prior Forge — TreePrior-nanoTabPFN", layout="wide")
    st.title("Sprout's Prior Forge — TreePrior-nanoTabPFN (Door 22)")
    st.caption(
        "Same 356,066-parameter transformer (`automl/nanoTabPFN`) · Same covariates p(X) & probit calibration · "
        "15 multi-seed checkpoints · 28 OpenML datasets · 5 mechanistic probes · 0 TabPFN API credits"
    )

    models = load_canonical_models()
    data = load_cached_results()

    t1, t2, t3, t4 = st.tabs(
        [
            "1. Live 2D Prior Forge",
            "2. Causal Smoking Gun (Noise & Gating)",
            "3. PriorFuse & 28 OpenML Datasets",
            "4. Calibration Audit, Weights & Verdict",
        ]
    )
    with t1:
        _render_live_forge(models, data)
    with t2:
        _render_causal_smoking_gun(data)
    with t3:
        _render_priorfuse_and_openml(data)
    with t4:
        _render_audit_and_falsification(data)


if __name__ == "__main__":
    main()
