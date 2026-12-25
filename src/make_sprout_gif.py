"""Generate looping 2D learning-evolution hero GIF (960x360, strictly < 1.5 MB).

Reads cached `results/eval/phase1_sprout_grids.npz` and `results/eval/phase1_mechanistic_probes.json`
to show the exact same 356,066-parameter nanoTabPFN backbone morphing across pretraining steps
0 -> 250 -> 1,000 -> 2,500 on Axis-Aligned Checkerboard and 45°-Rotated Checkerboard under
MLPPrior vs. TreePrior vs. HybridPrior (50/50).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
NPZ_PATH = ROOT / "results" / "eval" / "phase1_sprout_grids.npz"
PROBES_PATH = ROOT / "results" / "eval" / "phase1_mechanistic_probes.json"
OUT_GIF = ROOT / "assets" / "clips" / "sprout_boundary_evolution.gif"
TMP_FRAMES = ROOT / "exports" / "render_tmp_gif"

BG = "#0B1220"
CARD = "#111C33"
COLORS = {
    "mlp_prior": ("#38BDF8", "MLPPrior (Smooth)"),
    "tree_prior": ("#10B981", "TreePrior (Oblivious)"),
    "hybrid_50_50": ("#F59E0B", "HybridPrior (50/50)"),
}
PROB_CMAP = LinearSegmentedColormap.from_list(
    "sprout_prob", ["#0C4A6E", "#0284C7", "#1E293B", "#F43F5E", "#9F1239"]
)


def _axis_energy(grid: np.ndarray) -> float:
    gy, gx = np.gradient(grid)
    return float(np.mean(np.maximum(np.abs(gx), np.abs(gy)) ** 2) / (np.mean(gx ** 2 + gy ** 2) + 1e-12))


def _render_frame(
    frame_path: Path,
    gx: np.ndarray,
    gy: np.ndarray,
    X_pts: np.ndarray,
    y_pts: np.ndarray,
    grids: dict[str, np.ndarray],
    dataset_title: str,
    step_label: str,
    progress_frac: float,
) -> None:
    # 960x360 exact pixel dimensions at dpi=100 -> figsize=(9.6, 3.6)
    fig = plt.figure(figsize=(9.6, 3.6), dpi=100, facecolor=BG)
    gs = fig.add_gridspec(1, 3, left=0.035, right=0.965, top=0.76, bottom=0.14, wspace=0.12)

    # Top title strip
    fig.text(
        0.035,
        0.925,
        f"Sprout's 2D Boundary Evolution  ·  {dataset_title}",
        color="#F8FAFC",
        fontsize=12.5,
        fontweight="bold",
        va="center",
    )
    fig.text(
        0.035,
        0.84,
        "Exact same 356,066-param nanoTabPFN backbone · Shared p(X) & A*=0.85 calibration · Only the prior changes",
        color="#94A3B8",
        fontsize=8.3,
        va="center",
    )
    fig.text(
        0.965,
        0.90,
        step_label,
        color="#10B981" if "2,500" in step_label else "#38BDF8",
        fontsize=11.0,
        fontweight="bold",
        ha="right",
        va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#132238", edgecolor="#334155", linewidth=1.0),
    )

    extent = [float(gx[0]), float(gx[-1]), float(gy[0]), float(gy[-1])]
    m0 = y_pts == 0
    m1 = y_pts == 1

    for col_i, pr in enumerate(["mlp_prior", "tree_prior", "hybrid_50_50"]):
        ax = fig.add_subplot(gs[0, col_i], facecolor=CARD)
        g = grids[pr]
        accent, title = COLORS[pr]
        ax.imshow(g, origin="lower", extent=extent, cmap=PROB_CMAP, vmin=0.05, vmax=0.95, aspect="auto")
        ax.contour(gx, gy, g, levels=[0.5], colors=["#F8FAFC"], linewidths=1.3, linestyles="--", alpha=0.92)
        ax.scatter(X_pts[m0, 0], X_pts[m0, 1], s=10, c="#7DD3FC", edgecolors="#0B1220", linewidths=0.35, alpha=0.80)
        ax.scatter(X_pts[m1, 0], X_pts[m1, 1], s=10, c="#FDA4AF", edgecolors="#0B1220", linewidths=0.35, alpha=0.80)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.8)
        ax.set_title(title, color=accent, fontsize=9.8, fontweight="bold", pad=5)
        ae = _axis_energy(g)
        ax.set_xlabel(f"Axis-Align Energy: {ae:.3f}", color="#E2E8F0", fontsize=8.4, labelpad=4)

    # Bottom subtle progress hairline
    bar_ax = fig.add_axes([0.035, 0.025, 0.93, 0.015], facecolor="#1E293B")
    bar_ax.barh([0], [progress_frac], color="#10B981", height=1.0)
    bar_ax.set_xlim(0.0, 1.0)
    bar_ax.set_ylim(-0.5, 0.5)
    bar_ax.axis("off")

    fig.savefig(frame_path, dpi=100, facecolor=BG)
    plt.close(fig)


def build_hero_gif() -> Path:
    npz = np.load(NPZ_PATH)
    gx, gy = npz["grid_x"], npz["grid_y"]

    if TMP_FRAMES.exists():
        shutil.rmtree(TMP_FRAMES)
    TMP_FRAMES.mkdir(parents=True, exist_ok=True)
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)

    milestones = [0, 250, 1000, 2500]
    datasets = [
        ("checker", "Axis-Aligned Checkerboard", npz["checker_X"], npz["checker_y"]),
        ("rot45", "45°-Rotated Checkerboard", npz["rot45_X"], npz["rot45_y"]),
    ]

    # Build smooth frame sequence: 2 hold frames at step 0, 3 interp frames per transition, 5 hold frames at step 2500
    sequence = []
    for dkey, dtitle, Xd, yd in datasets:
        for idx, st in enumerate(milestones):
            g_cur = {pr: npz[f"grid_{pr}_step{st}_{dkey}"] for pr in COLORS}
            hold = 2 if st == 0 else (2 if st < 2500 else 6)
            for _ in range(hold):
                sequence.append((dtitle, Xd, yd, g_cur, f"STEP {st:,}"))
            if idx < len(milestones) - 1:
                st_next = milestones[idx + 1]
                g_nxt = {pr: npz[f"grid_{pr}_step{st_next}_{dkey}"] for pr in COLORS}
                for alpha in (0.33, 0.67):
                    g_mix = {pr: (1.0 - alpha) * g_cur[pr] + alpha * g_nxt[pr] for pr in COLORS}
                    st_mid = int(round((1.0 - alpha) * st + alpha * st_next))
                    sequence.append((dtitle, Xd, yd, g_mix, f"STEP {st_mid:,}"))

    total = len(sequence)
    for i, (dtitle, Xd, yd, g_dict, st_lbl) in enumerate(sequence):
        _render_frame(
            TMP_FRAMES / f"frame_{i:03d}.png",
            gx,
            gy,
            Xd,
            yd,
            g_dict,
            dtitle,
            st_lbl,
            progress_frac=(i + 1) / float(total),
        )

    palette = TMP_FRAMES / "palette.png"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "4",
            "-i",
            str(TMP_FRAMES / "frame_%03d.png"),
            "-vf",
            "palettegen=max_colors=128:stats_mode=diff",
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            "4",
            "-i",
            str(TMP_FRAMES / "frame_%03d.png"),
            "-i",
            str(palette),
            "-lavfi",
            "paletteuse=dither=bayer:bayer_scale=3",
            "-loop",
            "0",
            str(OUT_GIF),
        ],
        check=True,
    )

    size_kb = OUT_GIF.stat().st_size / 1024.0
    print(f"Saved {OUT_GIF} ({size_kb:.1f} KiB, {total} frames @ 4 fps, 960x360)", flush=True)
    assert size_kb < 1500.0, f"Hero GIF exceeded 1.5 MB: {size_kb:.1f} KiB"
    return OUT_GIF


if __name__ == "__main__":
    build_hero_gif()
