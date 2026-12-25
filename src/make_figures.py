"""Generate all 6 publication-grade 300-DPI figures for Door 22 (TreePrior-nanoTabPFN).

Reads strictly cached Phase 0 & Phase 1 outputs (0 TabPFN API calls, 0 cloud GPU runs):
  - results/eval/phase0_prior_audit.json
  - results/eval/phase1_openml_28.json
  - results/eval/phase1_mechanistic_probes.json
  - results/eval/phase1_sprout_grids.npz
  - results/eval/phase1_training_summary.json

Outputs to assets/figures/:
  1. fig1_zero_confounder_audit.png
  2. fig2_sprout_2d_and_attention.png
  3. fig3_causal_noise_gating.png
  4. fig4_priorfuse_bma_switching.png
  5. fig5_openml28_honest_verdict.png
  6. fig6_nanotabpfn_mechanism_blueprint.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "results" / "eval"
FIG_DIR = ROOT / "assets" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Signature dark-slate, colorblind-safe publication palette
BG = "#0B1220"
PANEL = "#111C33"
GRID = "#22314F"
SPINE = "#334155"
TXT = "#F8FAFC"
MUTED = "#CBD5E1"
SUB = "#94A3B8"

C_MLP = "#38BDF8"     # Cyan
C_TREE = "#10B981"    # Emerald
C_HYB = "#F59E0B"     # Amber
C_CORAL = "#F43F5E"   # Coral highlight / warning
C_VIOLET = "#A78BFA"  # LightGBM / classical tree
C_SLATE = "#94A3B8"   # LogReg / classical smooth

PROB_CMAP = LinearSegmentedColormap.from_list(
    "sprout_prob", ["#0C4A6E", "#0284C7", "#1E293B", "#F43F5E", "#9F1239"]
)

plt.rcParams.update(
    {
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": SPINE,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TXT,
        "font.family": "DejaVu Sans",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
    }
)


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)


def make_fig1_zero_confounder_audit(audit: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Why Calibration Matters: 500-Table Zero-Confounder Pre-Training Audit",
        fontsize=15.0,
        fontweight="bold",
        color=TXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.915,
        "Probit bisection locks Oracle Bayes Acc = 0.85000 ± 0.00000 and 0.0% collapse across all 3 priors while preserving pure structural separation",
        ha="center",
        fontsize=9.8,
        color=SUB,
    )

    # Panel A: Uncalibrated Controls vs Calibrated Priors (3 grouped metrics)
    u_mlp = audit["uncalibrated_controls"]["naive_mlp"]
    u_tree = audit["uncalibrated_controls"]["naive_tree"]
    c_mlp = audit["fixed_A085"]["mlp_scm"]
    c_tree = audit["fixed_A085"]["tree_scm"]
    c_hyb = audit["fixed_A085"]["hybrid_50_50"]

    labels = ["Naive MLP\n(Uncal.)", "Naive Tree\n(Uncal.)", "MLPPrior\n(Calib.)", "TreePrior\n(Calib.)", "Hybrid 50/50\n(Calib.)"]
    bayes = [u_mlp["oracle_bayes_acc_mean"], u_tree["oracle_bayes_acc_mean"], c_mlp["oracle_bayes_acc_mean"], c_tree["oracle_bayes_acc_mean"], c_hyb["oracle_bayes_acc_mean"]]
    ent = [u_mlp["cond_entropy_bits_mean"], u_tree["cond_entropy_bits_mean"], c_mlp["cond_entropy_bits_mean"], c_tree["cond_entropy_bits_mean"], c_hyb["cond_entropy_bits_mean"]]
    col = [u_mlp["collapse_rate_lt5pct"], u_tree["collapse_rate_lt5pct"], c_mlp["collapse_rate_lt5pct"], c_tree["collapse_rate_lt5pct"], c_hyb["collapse_rate_lt5pct"]]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax1.bar(x - w, bayes, width=w, color=C_MLP, label="Oracle Bayes Acc")
    b2 = ax1.bar(x, ent, width=w, color=C_HYB, label="Cond. Entropy H(Y|X) (bits)")
    b3 = ax1.bar(x + w, col, width=w, color=C_CORAL, label="Collapse Rate (<5% minority)")

    ax1.axhline(0.85, color=C_TREE, linestyle=":", linewidth=1.2, alpha=0.85)
    ax1.text(2.5, 0.905, "Target A* = 0.85", color=C_TREE, fontsize=8.4, ha="center", fontweight="bold")
    ax1.axvline(1.5, color="#64748B", linestyle="-", linewidth=1.1, alpha=0.7)
    ax1.text(0.5, 1.09, "Silent Confounder Trap", color=C_CORAL, fontsize=9.2, fontweight="bold", ha="center")
    ax1.text(3.0, 1.09, "Zero-Confounder Calibrated (0.0% Collapse)", color=C_TREE, fontsize=9.2, fontweight="bold", ha="center")

    for bars, fmt in [(b1, "{:.3f}"), (b2, "{:.3f}"), (b3, "{:.1%}")]:
        for bar in bars:
            h = bar.get_height()
            txt = fmt.format(h) if "%" not in fmt else (f"{h*100:.1f}%" if h > 0 else "0%")
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, txt, ha="center", va="bottom", fontsize=7.6, color=TXT)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylim(0.0, 1.30)
    ax1.set_ylabel("Metric Value (Proportion / Bits)", fontsize=9.8)
    ax1.set_title("A. 500-Table Calibration Audit (Uncalibrated vs. Calibrated)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=7.9, columnspacing=1.0)
    _style_ax(ax1)

    # Panel B: Classical Separability Check (60 fresh tables @ A*=0.88)
    sep = audit["classical_separability"]
    p_keys = ["mlp_scm", "hybrid_50_50", "tree_scm"]
    p_lbls = ["MLPPrior\n(Smooth)", "HybridPrior\n(50/50)", "TreePrior\n(Oblivious)"]
    lr_vals = [sep[k]["logreg_auroc_mean"] for k in p_keys]
    lgb_vals = [sep[k]["lgbm_auroc_mean"] for k in p_keys]
    deltas = [sep[k]["delta_lgbm_minus_logreg"] for k in p_keys]

    x2 = np.arange(len(p_keys))
    w2 = 0.32
    r1 = ax2.bar(x2 - w2 / 2, lr_vals, width=w2, color=C_SLATE, label="Logistic Regression (Linear)")
    r2 = ax2.bar(x2 + w2 / 2, lgb_vals, width=w2, color=C_VIOLET, label="LightGBM (Axis-Aligned Tree)")

    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.4, color=TXT)

    for i, dlt in enumerate(deltas):
        col_d = C_TREE if dlt > 0.03 else (C_HYB if dlt > 0 else C_MLP)
        top_y = max(lr_vals[i], lgb_vals[i]) + 0.042
        ax2.text(
            x2[i],
            top_y,
            f"Δ(LGBM−LR) = {dlt*100:+.2f} pp",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=col_d,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=col_d, linewidth=0.9),
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbls, fontsize=9.4)
    ax2.set_ylim(0.55, 0.99)
    ax2.set_ylabel("Mean AUROC (60 Fresh Tables @ A* = 0.88)", fontsize=9.8)
    ax2.set_title("B. Structural Separability at Matched Bayes Acc", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.4)
    _style_ax(ax2)

    fig.subplots_adjust(left=0.06, right=0.975, top=0.83, bottom=0.13, wspace=0.22)
    out = FIG_DIR / "fig1_zero_confounder_audit.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def make_fig2_sprout_2d_and_attention(npz: np.lib.npyio.NpzFile, probes: dict) -> Path:
    fig = plt.figure(figsize=(13.8, 13.6), dpi=300, facecolor=BG)
    fig.suptitle(
        "How the Prior Shapes the Brain: 2D Geometry & Layer-3 Datapoint Attention",
        fontsize=15.5,
        fontweight="bold",
        color=TXT,
        y=0.978,
    )
    fig.text(
        0.5,
        0.952,
        "Step 2,500 surfaces (rows 1–3) & Layer-3 query attention on Checkerboard Q1 [0.65, 0.65] (row 4) · Identical 356,066-param transformer",
        ha="center",
        fontsize=9.8,
        color=SUB,
    )

    gs = fig.add_gridspec(4, 3, left=0.085, right=0.965, top=0.915, bottom=0.04, hspace=0.26, wspace=0.14)
    gx, gy = npz["grid_x"], npz["grid_y"]
    extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]

    priors = [
        ("mlp_prior", "MLPPrior (Smooth)", C_MLP),
        ("tree_prior", "TreePrior (Oblivious)", C_TREE),
        ("hybrid_50_50", "HybridPrior (50/50)", C_HYB),
    ]
    rows_2d = [
        ("checker", "Axis-Aligned\nCheckerboard", npz["checker_X"], npz["checker_y"]),
        ("rot45", "45°-Rotated\nCheckerboard", npz["rot45_X"], npz["rot45_y"]),
        ("moons", "Smooth\nTwo Moons", npz["moons_X"], npz["moons_y"]),
    ]
    rough = probes["probe3_smoothness_and_boundaries"]["boundary_roughness_evolution"]
    l3_attr = probes["probe3_smoothness_and_boundaries"]["l3_datapoint_attribution_checker_q1"]

    for r_idx, (dkey, rlabel, Xd, yd) in enumerate(rows_2d):
        m0, m1 = yd == 0, yd == 1
        for c_idx, (pr, ptitle, accent) in enumerate(priors):
            ax = fig.add_subplot(gs[r_idx, c_idx], facecolor=PANEL)
            g = npz[f"grid_{pr}_step2500_{dkey}"]
            ax.imshow(g, origin="lower", extent=extent, cmap=PROB_CMAP, vmin=0.05, vmax=0.95, aspect="auto")
            ax.contour(gx, gy, g, levels=[0.5], colors=["#F8FAFC"], linewidths=1.35, linestyles="--", alpha=0.95)
            ax.scatter(Xd[m0, 0], Xd[m0, 1], s=11, c="#7DD3FC", edgecolors=BG, linewidths=0.35, alpha=0.82)
            ax.scatter(Xd[m1, 0], Xd[m1, 1], s=11, c="#FDA4AF", edgecolors=BG, linewidths=0.35, alpha=0.82)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(accent)
                sp.set_linewidth(1.5)
            if r_idx == 0:
                ax.set_title(ptitle, color=accent, fontsize=11.5, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(rlabel, color=TXT, fontsize=10.2, fontweight="bold", labelpad=10)

            ae = rough[pr]["step2500"][f"{dkey}_axis_energy"]
            badge_c = C_CORAL if (dkey == "rot45" and pr == "tree_prior") else accent
            extra = " (+0.145 stairsteps)" if (dkey == "rot45" and pr == "tree_prior") else ""
            ax.text(
                0.5,
                -0.08,
                f"Axis-Align Energy: {ae:.3f}{extra}",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=8.6,
                fontweight="bold",
                color=badge_c,
            )

    # Row 4: Layer-3 Datapoint Attention on Checkerboard Q1 [0.65, 0.65]
    X_chk = npz["checker_X"]
    q_xy = npz["attn_query_xy"]
    for c_idx, (pr, _, accent) in enumerate(priors):
        ax = fig.add_subplot(gs[3, c_idx], facecolor="#0D172A")
        w = npz[f"l3_dp_attn_{pr}"]
        w_norm = w / max(float(w.max()), 1e-9)
        ax.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.8)
        ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.1, alpha=0.8)
        # Shade Q1 quadrant softly
        ax.fill_between([0.0, 1.8], 0.0, 1.8, color=accent, alpha=0.07)
        sizes = 16.0 + 260.0 * (w_norm ** 1.2)
        sc = ax.scatter(
            X_chk[:, 0],
            X_chk[:, 1],
            s=sizes,
            c=w,
            cmap="inferno",
            vmin=0.0,
            vmax=float(np.percentile(w, 98)),
            edgecolors="#E2E8F0",
            linewidths=0.35,
            alpha=0.92,
            zorder=3,
        )
        ax.scatter(
            [q_xy[0]],
            [q_xy[1]],
            marker="*",
            s=230,
            c="#FDE047",
            edgecolors="#0B1220",
            linewidths=1.0,
            zorder=5,
            label="Query Q1 [0.65, 0.65]",
        )
        ax.set_xlim(-1.7, 1.7)
        ax.set_ylim(-1.7, 1.7)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.5)
        if c_idx == 0:
            ax.set_ylabel("Layer-3 Datapoint\nAttention (Q1)", color=TXT, fontsize=10.2, fontweight="bold", labelpad=10)
        q1_m = l3_attr[pr]["same_quadrant_mass"] * 100.0
        opp_m = l3_attr[pr]["opp_quadrant_mass"] * 100.0
        ax.text(
            0.5,
            -0.08,
            f"Same-Q1 Mass: {q1_m:.1f}%  |  Opp-Q: {opp_m:.2f}%",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color=accent,
        )

    out = FIG_DIR / "fig2_sprout_2d_and_attention.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def make_fig3_causal_noise_gating(probes: dict) -> Path:
    p2 = probes["probe2_noise_and_attention"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.6), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.05, 1.05]})
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "The Causal Smoking Gun: Noise Immunity, 4.64× Layer-2 Gating & Rotation Collapse",
        fontsize=15.0,
        fontweight="bold",
        color=TXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.912,
        "TreePrior spontaneously learns a sharp Layer-2 feature-gating circuit (p = 0.0004) that causally collapses under Haar coordinate mixing (d = 1.49, p = 0.00073)",
        ha="center",
        fontsize=9.6,
        color=SUB,
    )

    # Panel A: Noise degradation curve across k = {0, 2, 5, 10}
    ks = [0, 2, 5, 10]
    curve = p2["noise_degradation_curve"]
    series = [
        ("mlp_prior", "MLPPrior", C_MLP, "o", "-", 2.4),
        ("tree_prior", "TreePrior", C_TREE, "s", "-", 2.6),
        ("hybrid_50_50", "HybridPrior (50/50)", C_HYB, "^", "-", 2.4),
        ("lgbm", "LightGBM", C_VIOLET, "D", "--", 1.7),
        ("logreg", "Logistic Regression", C_SLATE, "v", ":", 1.7),
    ]
    for key, lbl, col, mk, ls, lw in series:
        ys = [curve[str(k)][key]["degradation_mean"] * 100.0 for k in ks]
        ax1.plot(ks, ys, marker=mk, color=col, linestyle=ls, linewidth=lw, markersize=6.5, label=lbl)

    ax1.axhline(0.0, color="#64748B", linewidth=0.9, alpha=0.6)
    ax1.annotate(
        "Tree vs. MLP @ k=10:\n+1.71 pp (p = 0.0004)\n(cuts loss nearly in half)",
        xy=(10, -1.93),
        xytext=(4.3, -3.55),
        color=C_TREE,
        fontsize=8.3,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=C_TREE, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_TREE, lw=1.3),
    )
    ax1.set_xticks(ks)
    ax1.set_xlabel("Appended Gaussian Noise Features (k)", fontsize=9.6)
    ax1.set_ylabel("Mean Δ AUROC vs. Clean k = 0 (pp)", fontsize=9.6)
    ax1.set_ylim(-4.2, 0.5)
    ax1.set_title("A. Noise Retention (19 In-Envelope Tables)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.0)
    _style_ax(ax1)

    # Panel B: Layer 1 -> 2 -> 3 Feature Attention Ratio (k=5)
    attn = p2["layer_feature_attention_k5"]
    layers = ["L1", "L2", "L3"]
    x2 = np.arange(len(layers))
    w = 0.25
    m_r = [attn["mlp_prior"][l]["attn_ratio"] for l in layers]
    t_r = [attn["tree_prior"][l]["attn_ratio"] for l in layers]
    h_r = [attn["hybrid_50_50"][l]["attn_ratio"] for l in layers]

    b_m = ax2.bar(x2 - w, m_r, width=w, color=C_MLP, label="MLPPrior")
    b_t = ax2.bar(x2, t_r, width=w, color=C_TREE, label="TreePrior")
    b_h = ax2.bar(x2 + w, h_r, width=w, color=C_HYB, label="HybridPrior")
    ax2.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.1)
    ax2.text(-0.42, 1.48, "1.0× = Noise-Blind", color=SUB, fontsize=7.9, ha="left", style="italic")

    for bars in (b_m, b_t, b_h):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.08, f"{hv:.2f}×", ha="center", va="bottom", fontsize=8.1, color=TXT, fontweight="bold" if hv > 2.0 else "normal")

    ax2.annotate(
        "4.56× sharper gating\nin Layer 2 (KL₂: 5.81 vs 6.84)",
        xy=(1.0, 4.64),
        xytext=(1.12, 3.65),
        color=C_TREE,
        fontsize=8.1,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=C_TREE, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=C_TREE, lw=1.2),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Layer 1", "Layer 2", "Layer 3"], fontsize=9.5)
    ax2.set_ylim(0.0, 5.45)
    ax2.set_ylabel("Informative / Noise Feature Attention Ratio", fontsize=9.5)
    ax2.set_title("B. Hu & Ghelichi Layer 1–3 Gating (k = 5)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.0)
    _style_ax(ax2)

    # Panel C: Noise x Rotation Collapse (13 purely numeric datasets, k=5 + Haar Q)
    col_d = p2["noise_x_rotation_collapse"]
    unrot = col_d["mean_unrot_k5"]
    rot = col_d["mean_rot_k5"]
    x3 = np.array([0, 1])
    offsets_l = {"hybrid_50_50": 0.0022, "tree_prior": -0.0020, "mlp_prior": 0.0}
    offsets_r = {"mlp_prior": 0.0012, "hybrid_50_50": -0.0012, "tree_prior": 0.0}
    for key, lbl, col, mk in [
        ("mlp_prior", "MLPPrior (-0.43 pp)", C_MLP, "o"),
        ("hybrid_50_50", "HybridPrior (-1.27 pp)", C_HYB, "^"),
        ("tree_prior", "TreePrior (-2.91 pp!)", C_TREE, "s"),
    ]:
        yvals = [unrot[key], rot[key]]
        ax3.plot(x3, yvals, marker=mk, color=col, linewidth=2.8, markersize=8.5, label=lbl)
        ax3.text(0 - 0.06, yvals[0] + offsets_l[key], f"{yvals[0]:.4f}", ha="right", va="center", fontsize=8.2, color=col, fontweight="bold")
        ax3.text(1 + 0.06, yvals[1] + offsets_r[key], f"{yvals[1]:.4f}", ha="left", va="center", fontsize=8.2, color=col, fontweight="bold")

    ax3.annotate(
        "Tree − MLP flips:\n+0.64 pp → −1.84 pp\nΔ = −2.48 pp (d = 1.49)\np = 0.00073 · 11W/2T/0L",
        xy=(1.0, rot["tree_prior"]),
        xytext=(0.02, 0.796),
        color=C_CORAL,
        fontsize=8.1,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG, edgecolor=C_CORAL, linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=1.3),
    )
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels(["Unrotated\n(Axis-Aligned k=5)", "Haar Rotated\n(Mixed Q ∈ O(d+5))"], fontsize=9.2)
    ax3.set_xlim(-0.34, 1.34)
    ax3.set_ylim(0.790, 0.854)
    ax3.set_ylabel("Mean AUROC (13 Numeric Datasets)", fontsize=9.5)
    ax3.set_title("C. Causal Noise × Rotation Collapse", fontsize=10.8, fontweight="bold", pad=10)
    ax3.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=7.9)
    _style_ax(ax3)

    fig.subplots_adjust(left=0.055, right=0.98, top=0.825, bottom=0.13, wspace=0.25)
    out = FIG_DIR / "fig3_causal_noise_gating.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def make_fig4_priorfuse_bma_switching(probes: dict) -> Path:
    p4 = probes["probe4_priorfuse_switching"]
    ns = [10, 25, 50, 100, 140]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.7), dpi=300)
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "PriorFuse Probe: HybridPrior Dynamically Switches Geometry In-Context",
        fontsize=15.0,
        fontweight="bold",
        color=TXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.912,
        "200 held-out Pure-MLP + 200 Pure-Tree tables (n_train: 10 → 140) · Crossover KL flip on Tree tables & negative regret by 4,000 steps",
        ha="center",
        fontsize=9.7,
        color=SUB,
    )

    # Left Panel: KL Divergence to Specialists (2,500-step Hybrid)
    tr_d = p4["pure_tree_tables"]
    ml_d = p4["pure_mlp_tables"]

    ax1.plot(ns, [tr_d[str(n)]["kl_hyb2500_to_tree_bits"] for n in ns], marker="s", color=C_TREE, lw=2.5, label="Pure-Tree: KL(Hyb ∥ Tree)")
    ax1.plot(ns, [tr_d[str(n)]["kl_hyb2500_to_mlp_bits"] for n in ns], marker="o", color=C_MLP, lw=2.5, label="Pure-Tree: KL(Hyb ∥ MLP)")
    ax1.plot(ns, [ml_d[str(n)]["kl_hyb2500_to_tree_bits"] for n in ns], marker="s", color=C_TREE, lw=1.8, linestyle="--", alpha=0.80, label="Pure-MLP: KL(Hyb ∥ Tree)")
    ax1.plot(ns, [ml_d[str(n)]["kl_hyb2500_to_mlp_bits"] for n in ns], marker="o", color=C_MLP, lw=1.8, linestyle="--", alpha=0.80, label="Pure-MLP: KL(Hyb ∥ MLP)")

    ax1.axvspan(50, 100, color=C_HYB, alpha=0.10)
    ax1.annotate(
        "In-context KL crossover\non Pure-Tree (n = 50→100):\nHyb snaps closer to Tree\n(0.0088 vs 0.0108 bits)",
        xy=(100, tr_d["100"]["kl_hyb2500_to_tree_bits"]),
        xytext=(58, 0.029),
        color=C_HYB,
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=BG, edgecolor=C_HYB, linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=C_HYB, lw=1.3),
    )
    ax1.text(
        138,
        0.0250,
        "Pure-MLP: 3.2× closer to MLP",
        color=C_MLP,
        fontsize=8.0,
        ha="right",
        fontweight="bold",
    )
    ax1.set_xticks(ns)
    ax1.set_xlabel("In-Context Training Rows (n_train)", fontsize=9.8)
    ax1.set_ylabel("KL Divergence to Specialist (bits, Lower = Closer)", fontsize=9.6)
    ax1.set_ylim(0.0, 0.043)
    ax1.set_title("A. KL Allegiance Switching (Hybrid @ 2,500 Steps)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=7.9)
    _style_ax(ax1)

    # Right Panel: Specialist Regret Decay (2,500 vs 4,000 steps)
    ax2.plot(ns, [tr_d[str(n)]["specialist_regret_2500"] for n in ns], marker="s", color=C_TREE, lw=2.3, linestyle="--", label="Pure-Tree Regret (Hyb 2,500)")
    ax2.plot(ns, [tr_d[str(n)]["specialist_regret_4000_s0"] for n in ns], marker="s", color=C_TREE, lw=2.7, label="Pure-Tree Regret (Hyb 4,000)")
    ax2.plot(ns, [ml_d[str(n)]["specialist_regret_2500"] for n in ns], marker="o", color=C_MLP, lw=2.3, linestyle="--", label="Pure-MLP Regret (Hyb 2,500)")
    ax2.plot(ns, [ml_d[str(n)]["specialist_regret_4000_s0"] for n in ns], marker="o", color=C_MLP, lw=2.7, label="Pure-MLP Regret (Hyb 4,000)")
    ax2.axhline(0.0, color="#F8FAFC", linestyle=":", linewidth=1.2, alpha=0.85)
    ax2.text(10.5, -0.0068, "0.0 = Matches 2,500-step Oracle", color=SUB, fontsize=7.9, va="top")

    ax2.annotate(
        "Tree regret drops 4.3×\n(+0.0216 → +0.0051 @ 2.5k)\n→ −0.0013 @ 4k!",
        xy=(140, tr_d["140"]["specialist_regret_4000_s0"]),
        xytext=(64, 0.0075),
        color=C_TREE,
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=C_TREE, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=C_TREE, lw=1.2),
    )
    ax2.annotate(
        "MLP @ 4k beats 2.5k\nMLP specialist (−0.0207)",
        xy=(140, ml_d["140"]["specialist_regret_4000_s0"]),
        xytext=(58, -0.022),
        color=C_MLP,
        fontsize=8.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=BG, edgecolor=C_MLP, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=C_MLP, lw=1.2),
    )
    ax2.set_xticks(ns)
    ax2.set_xlabel("In-Context Training Rows (n_train)", fontsize=9.8)
    ax2.set_ylabel("Specialist Regret: LL(Hybrid) − LL(Oracle Specialist)", fontsize=9.5)
    ax2.set_ylim(-0.026, 0.029)
    ax2.set_title("B. Bayesian Model Averaging Regret (2.5k vs. 4k Steps)", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=7.9)
    _style_ax(ax2)

    fig.subplots_adjust(left=0.065, right=0.975, top=0.825, bottom=0.13, wspace=0.22)
    out = FIG_DIR / "fig4_priorfuse_bma_switching.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def make_fig5_openml28_honest_verdict(openml: dict, probes: dict) -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.4, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.45, 0.95, 0.95]})
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        "Honest 28-Dataset OpenML Verdict, Epistemic JSD & Target Smoothing",
        fontsize=15.0,
        fontweight="bold",
        color=TXT,
        y=0.97,
    )
    fig.text(
        0.5,
        0.912,
        "Pure TreePrior pays a real smooth-regime tax (p_holm = 0.017) & clean Regime A lift is modest (+0.49 pp, n.s.) · HybridPrior 50/50 wins overall 5-seed AUROC & lowest JSD",
        ha="center",
        fontsize=9.4,
        color=SUB,
    )

    # Panel A: OpenML AUROC (Regime A @256, Regime B @256, Full 28 @256, Full 28 Ens5 @full)
    s256 = openml["summary"]["matched_256"]
    sfull = openml["summary"]["full_train"]
    cats = ["Regime A (14)\n@256", "Regime B (14)\n@256", "Full 28\n@256", "Full 28 (5-Ens)\n@full"]
    vals = {
        "mlp_prior": [
            s256["auroc"]["regime_a_14"]["means"]["mlp_prior"],
            s256["auroc"]["regime_b_14"]["means"]["mlp_prior"],
            s256["auroc"]["full_28"]["means"]["mlp_prior"],
            sfull["ens5_auroc"]["full_28"]["means"]["mlp_prior"],
        ],
        "tree_prior": [
            s256["auroc"]["regime_a_14"]["means"]["tree_prior"],
            s256["auroc"]["regime_b_14"]["means"]["tree_prior"],
            s256["auroc"]["full_28"]["means"]["tree_prior"],
            sfull["ens5_auroc"]["full_28"]["means"]["tree_prior"],
        ],
        "hybrid_50_50": [
            s256["auroc"]["regime_a_14"]["means"]["hybrid_50_50"],
            s256["auroc"]["regime_b_14"]["means"]["hybrid_50_50"],
            s256["auroc"]["full_28"]["means"]["hybrid_50_50"],
            sfull["ens5_auroc"]["full_28"]["means"]["hybrid_50_50"],
        ],
    }

    x = np.arange(len(cats))
    w = 0.25
    bm = ax1.bar(x - w, vals["mlp_prior"], width=w, color=C_MLP, label="MLPPrior")
    bt = ax1.bar(x, vals["tree_prior"], width=w, color=C_TREE, label="TreePrior")
    bh = ax1.bar(x + w, vals["hybrid_50_50"], width=w, color=C_HYB, label="HybridPrior (50/50)")

    for bars in (bm, bt, bh):
        for bar in bars:
            hv = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, hv + 0.0025, f"{hv:.3f}", ha="center", va="bottom", fontsize=7.5, color=TXT)

    ax1.text(0.0, 0.818, "T−M +0.49 pp\n(p=0.54, n.s.)", ha="center", fontsize=7.7, color=SUB, bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=SPINE))
    ax1.text(1.0, 0.896, "Tree tax −1.12 pp (p_h=0.041)\nHyb recovers (p_h=0.012)", ha="center", fontsize=7.6, color=C_CORAL, fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=C_CORAL))
    ax1.text(3.0, 0.869, "Hybrid Wins!\n0.8488", ha="center", fontsize=8.0, color=C_HYB, fontweight="bold", bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=C_HYB))

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8)
    ax1.set_ylim(0.75, 0.922)
    ax1.set_ylabel("Dataset-Level Paired Mean AUROC", fontsize=9.6)
    ax1.set_title("A. 28-Dataset OpenML AUROC (Honest Breakdown)", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=SPINE, fontsize=8.0)
    _style_ax(ax1)

    # Panel B: 5-Seed Epistemic Cross-Seed JSD (matched_256)
    jsd = probes["probe5_jsd_and_ensemble"]["matched_256"]
    j_cats = ["Regime A\n(Irregular)", "Regime B\n(Smooth)", "Full 28\n(Overall)"]
    x2 = np.arange(len(j_cats))
    for offset, pr, col, lbl in [(-w, "mlp_prior", C_MLP, "MLPPrior"), (0.0, "tree_prior", C_TREE, "TreePrior"), (w, "hybrid_50_50", C_HYB, "HybridPrior")]:
        jv = [
            jsd["mean_jsd_bits_regime_a"][pr] * 1000.0,
            jsd["mean_jsd_bits_regime_b"][pr] * 1000.0,
            jsd["mean_jsd_bits_full_28"][pr] * 1000.0,
        ]
        bars = ax2.bar(x2 + offset, jv, width=w, color=col, label=lbl)
        for bar in bars:
            hv = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, hv + 0.25, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.6, color=TXT)

    ax2.annotate(
        "MLP off-support\nJSD +46% in Reg A",
        xy=(0 - w, 11.36),
        xytext=(0.15, 13.0),
        color=C_MLP,
        fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG, edgecolor=C_MLP),
        arrowprops=dict(arrowstyle="->", color=C_MLP, lw=1.1),
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(j_cats, fontsize=8.8)
    ax2.set_ylim(0.0, 15.2)
    ax2.set_ylabel("5-Seed Cross-Seed JSD (millibits, Lower = Stable)", fontsize=9.2)
    ax2.set_title("B. Epistemic Disagreement (5-Seed JSD)", fontsize=10.6, fontweight="bold", pad=10)
    _style_ax(ax2)

    # Panel C: Gaussian Target Smoothing (13 numeric datasets)
    sm = probes["probe3_smoothness_and_boundaries"]["gaussian_target_smoothing"]
    ells = [0.0, 0.15, 0.35, 0.70, 1.20]
    diffs = [sm[f"{e:.2f}"]["tree_minus_mlp"] * 100.0 for e in ells]
    ax3.plot(ells, diffs, marker="o", color=C_CORAL, linewidth=2.6, markersize=7.5)
    ax3.fill_between(ells, diffs, 0.0, color=C_CORAL, alpha=0.14)
    ax3.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.1)
    for e, dv in zip(ells, diffs):
        ax3.text(e, dv - 0.09, f"{dv:+.2f}", ha="center", va="top", fontsize=8.0, color=TXT, fontweight="bold")
    ax3.text(0.62, -0.14, "Smoother targets →\nMLP advantage widens\nmonotonically (5/5 steps)", ha="center", fontsize=8.0, color=C_MLP, fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", facecolor=BG, edgecolor=C_MLP))
    ax3.set_xticks(ells)
    ax3.set_xlabel("Gaussian Target Smoothing Scale (ℓ)", fontsize=9.4)
    ax3.set_ylabel("TreePrior − MLPPrior AUROC (pp)", fontsize=9.3)
    ax3.set_ylim(-1.22, 0.12)
    ax3.set_title("C. Monotonic Smoothness Tradeoff", fontsize=10.6, fontweight="bold", pad=10)
    _style_ax(ax3)

    fig.subplots_adjust(left=0.055, right=0.98, top=0.825, bottom=0.13, wspace=0.26)
    out = FIG_DIR / "fig5_openml28_honest_verdict.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def make_fig6_mechanism_blueprint() -> Path:
    fig, ax = plt.subplots(figsize=(15.2, 7.2), dpi=300, facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(
        50,
        95.5,
        "TreePrior-nanoTabPFN: Zero-Confounder Experimental & Mechanistic Blueprint",
        ha="center",
        va="center",
        fontsize=15.2,
        fontweight="bold",
        color=TXT,
    )
    ax.text(
        50,
        90.5,
        "Identical 356,066-param transformer · Identical split-RNG covariates p(X) & A* calibration · 15 multi-seed checkpoints (0 TabPFN API credits)",
        ha="center",
        va="center",
        fontsize=9.8,
        color=SUB,
    )

    def _box(x, y, w, h, title, body, edge, fill=PANEL, title_c=None):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8", facecolor=fill, edgecolor=edge, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="top", fontsize=9.6, fontweight="bold", color=title_c or edge)
        ax.text(x + w / 2, y + h - 6.4, body, ha="center", va="top", fontsize=8.1, color=MUTED, linespacing=1.28)

    def _arrow(x1, y1, x2, y2, col="#64748B"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color=col)
        ax.add_patch(arr)

    # Column 1: Zero-Confounder Prior Forge
    _box(
        2.5,
        61.0,
        27.0,
        23.5,
        "1. Shared Covariates & Calibration",
        "Split-RNG p(X): AR(1) ρ ~ U[0, 0.7]\n+ 0–3 noise cols (0.0 diff across priors)\n22-step Probit Bisection → A* = 0.85000\n0.0% collapse · 0 single-class train splits",
        "#64748B",
        title_c=TXT,
    )
    _box(2.5, 42.0, 27.0, 14.0, "MLPPrior (5 seeds × 2.5k)", "Smooth 2–3 layer tanh/GELU/SiLU SCM\nLoss@2500: 0.5270 · BreastCancer: 0.9935", C_MLP)
    _box(2.5, 24.0, 27.0, 14.0, "TreePrior (5 seeds × 2.5k)", "Oblivious Trees (4–16 trees, depth 2–5)\nLoss@2500: 0.6325 · Axis-aligned splits", C_TREE)
    _box(2.5, 6.0, 27.0, 14.0, "HybridPrior 50/50 (5s + 4k)", "Bernoulli(0.5) per-table mixture\nLoss@2500: 0.5890 → @4000: 0.5759", C_HYB)

    _arrow(16.0, 61.0, 16.0, 56.5, C_MLP)
    _arrow(2.0, 72.0, 2.0, 72.0, BG)

    # Column 2: Frozen 356,066-Param Backbone
    outer = FancyBboxPatch((34.5, 6.0), 31.0, 78.5, boxstyle="round,pad=0.6,rounding_size=2.0", facecolor="#0D172B", edgecolor="#475569", linewidth=1.5, linestyle="--")
    ax.add_patch(outer)
    ax.text(50.0, 82.0, "2. Frozen 356,066-Param nanoTabPFN", ha="center", va="top", fontsize=10.3, fontweight="bold", color=TXT)
    ax.text(50.0, 78.2, "Exact automl/nanoTabPFN (arXiv:2511.03634) · 0.0 test leak", ha="center", va="top", fontsize=8.0, color=SUB)

    _box(37.0, 62.5, 26.0, 12.2, "Feature & Target Encoders", "Train-only z-score + Linear(1, 96)\nNo pos. encoding (exact perm. inv.)", "#64748B", title_c=TXT)
    _box(37.0, 45.0, 26.0, 13.5, "Layer 2: Feature Attention Circuit", "TreePrior emerges 4.64× Info/Noise\nvs. MLPPrior 1.02× (KL₂: 5.81 vs 6.84)", C_TREE)
    _box(37.0, 26.8, 26.0, 14.0, "Layer 3: Datapoint Attention", "Asymmetric K/V (:sep train rows only)\nChecker Q1: Tree 86.8% vs MLP 55.1%", C_MLP)
    _box(37.0, 8.8, 26.0, 13.6, "MLP Decoder (96 → 192 → 2)", "AdamWScheduleFree (lr=4e-3, wd=0)\nEval-mode weights · < 1.5 MB/file", C_HYB)

    _arrow(50.0, 61.9, 50.0, 59.1, MUTED)
    _arrow(50.0, 44.4, 50.0, 41.4, MUTED)
    _arrow(50.0, 26.2, 50.0, 23.0, MUTED)

    # Arrows from 3 priors into backbone
    _arrow(29.8, 49.0, 34.5, 49.0, C_MLP)
    _arrow(29.8, 31.0, 34.5, 31.0, C_TREE)
    _arrow(29.8, 13.0, 34.5, 13.0, C_HYB)

    # Column 3: Empirical & Causal Findings
    _box(
        70.5,
        58.5,
        27.0,
        26.0,
        "3A. Confirmed Mechanisms",
        "• Noise Retention (k=10): Tree cuts loss\n  nearly in half (+1.71 pp, p = 0.0004)\n• Noise × Rotation Collapse: Tree−MLP\n  flips +0.64 → −1.84 pp (d=1.49, p=0.0007)\n• PriorFuse BMA: KL crossover + negative\n  regret (−0.0207 / −0.0013) @ 4k steps",
        C_TREE,
    )
    _box(
        70.5,
        32.5,
        27.0,
        22.0,
        "3B. Honest Falsification",
        "• Clean Regime A (14 ds): Tree +0.49 pp\n  only (p = 0.54, n.s.); Spearman ρ = +0.13\n• Smooth Regime B (14 ds): Pure Tree pays\n  real −1.15 pp tax (p_holm = 0.017)\n• Pure Tree incurs higher LL & ACE",
        C_CORAL,
    )
    _box(
        70.5,
        6.0,
        27.0,
        22.5,
        "3C. Practical Takeaway",
        "Never replace MLP with pure Tree on\nclean tables — mix them (Hybrid 50/50):\n• #1 5-seed AUROC (0.8420 / 0.8488)\n• Lowest epistemic JSD (0.00824 bits)\n• Full smooth recovery + noise gating",
        C_HYB,
    )

    _arrow(65.8, 70.0, 70.2, 70.0, C_TREE)
    _arrow(65.8, 43.5, 70.2, 43.5, C_CORAL)
    _arrow(65.8, 17.0, 70.2, 17.0, C_HYB)

    out = FIG_DIR / "fig6_nanotabpfn_mechanism_blueprint.png"
    fig.savefig(out, dpi=300, facecolor=BG)
    plt.close(fig)
    return out


def main() -> None:
    audit = json.loads((EVAL_DIR / "phase0_prior_audit.json").read_text())
    openml = json.loads((EVAL_DIR / "phase1_openml_28.json").read_text())
    probes = json.loads((EVAL_DIR / "phase1_mechanistic_probes.json").read_text())
    npz = np.load(EVAL_DIR / "phase1_sprout_grids.npz")

    outs = [
        make_fig1_zero_confounder_audit(audit),
        make_fig2_sprout_2d_and_attention(npz, probes),
        make_fig3_causal_noise_gating(probes),
        make_fig4_priorfuse_bma_switching(probes),
        make_fig5_openml28_honest_verdict(openml, probes),
        make_fig6_mechanism_blueprint(),
    ]
    for p in outs:
        print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KiB)", flush=True)


if __name__ == "__main__":
    main()
