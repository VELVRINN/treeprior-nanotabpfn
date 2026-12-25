"""7-Beat Documentary Walkthrough Script for TreePrior-nanoTabPFN (Door 22, Ryan Qwen3-TTS).

Every number matches our verified Phase 0 & Phase 1 cached outputs (`phase0_prior_audit.json`,
`phase1_training_summary.json`, `phase1_openml_28.json`, `phase1_mechanistic_probes.json`).
Running this script writes `docs/video_script.md` and `exports/render_tmp/script_manifest.json`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]

INSTRUCT = (
    "Calm, warm, confident male tech explainer speaking at a steady unhurried pace "
    "with natural pauses, clear articulation, and friendly energy."
)
INTRO_SILENCE_S = 0.30
OUTRO_TAIL_S = 1.35

BEATS_META: dict[int, str] = {
    1: "01 · Sprout's Question",
    2: "02 · Zero-Confounder Audit",
    3: "03 · Inside the Brain",
    4: "04 · 4.64x Causal Gating",
    5: "05 · PriorFuse Switching",
    6: "06 · Honest 28-DS Verdict",
    7: "07 · Shared Weights & Repro",
}


@dataclass(frozen=True)
class ScriptChunk:
    chunk_id: str
    beat: int
    spoken: str
    caption: str
    pause_after_s: float
    visual_kind: str  # "evo_clip", "figure", "app_clip", "outro_card"
    visual_target: str
    lower_third_title: Optional[str] = None
    lower_third_sub: Optional[str] = None
    spotlight_mode: Optional[str] = None  # "lr_split", "fig2_split", "three_panel", "blueprint_cols"
    clip_offset_s: Optional[float] = None
    chime_at_s: Optional[float] = None


SCRIPT_CHUNKS: list[ScriptChunk] = [
    # --- Beat 1: Sprout's Question — How Does a Prior Shape a Brain? (~24s) ---
    ScriptChunk(
        chunk_id="b1_c1",
        beat=1,
        spoken=(
            "Sprout asked a deceptively simple question: how does a synthetic prior actually shape "
            "a tabular foundation model's brain? Here is the exact same three-hundred-fifty-six-thousand-parameter "
            "nano Tab P-F-N architecture, trained on zero real data."
        ),
        caption="Exact same 356,066-param nanoTabPFN backbone · Trained strictly on synthetic tables (0 real rows).",
        pause_after_s=0.26,
        visual_kind="evo_clip",
        visual_target="exports/render_tmp/sprout_evolution_1080p.mp4",
        lower_third_title="TREEPRIOR-NANOTABPFN · ADVENT OF TABPFN-4 DOOR 22",
        lower_third_sub="Same 356,066-Param Transformer · Same p(X) · Only the Synthetic Prior Changes",
        clip_offset_s=0.0,
    ),
    ScriptChunk(
        chunk_id="b1_c2",
        beat=1,
        spoken=(
            "Change only the prior equations from smooth neural nets to oblivious decision trees, "
            "and watch the left model learn curved boundaries while the right snaps into crisp orthogonal stairsteps."
        ),
        caption="MLPPrior learns smooth curves; TreePrior snaps into axis-aligned stairsteps; HybridPrior blends both.",
        pause_after_s=0.62,
        visual_kind="evo_clip",
        visual_target="exports/render_tmp/sprout_evolution_1080p.mp4",
        clip_offset_s=13.5,
    ),
    # --- Beat 2: Zero-Confounder Engineering (~28s) ---
    ScriptChunk(
        chunk_id="b2_c1",
        beat=2,
        spoken=(
            "Before comparing priors, we had to eliminate a silent trap. Uncalibrated naive trees "
            "collapse into single-class tables forty percent of the time and carry a hidden difficulty mismatch."
        ),
        caption="Uncalibrated Naive Tree collapses 40.4% (134/500 train splits) with 2.44x entropy mismatch vs. Naive MLP.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig1_zero_confounder_audit.png",
        lower_third_title="ZERO-CONFOUNDER PRE-TRAINING AUDIT",
        lower_third_sub="500 Audited Tables per Prior · Shared Split-RNG p(X) + 22-Step Probit Bisection",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b2_c2",
        beat=2,
        spoken=(
            "Using split-stream shared covariates and twenty-two-step probit bisection, we lock every prior "
            "to exact zero point eight five Bayes accuracy and zero collapse, then train fifteen full checkpoints across five seeds."
        ),
        caption="Calibrated priors lock A* = 0.85000 ± 0.00000 (0.0% collapse) · 15 checkpoints trained across 5 seeds.",
        pause_after_s=0.62,
        visual_kind="figure",
        visual_target="assets/figures/fig6_nanotabpfn_mechanism_blueprint.png",
        spotlight_mode="blueprint_cols",
    ),
    # --- Beat 3: Inside the Transformer's Brain (~30s) ---
    ScriptChunk(
        chunk_id="b3_c1",
        beat=3,
        spoken=(
            "Look inside the trained weights on a forty-five-degree rotated checkerboard. "
            "M-L-P Prior tracks the diagonal cleanly, while Tree Prior hallucinates stairsteps, "
            "raising axis-alignment energy by zero point one four five."
        ),
        caption="45°-Rotated Checkerboard: TreePrior hallucinates axis-aligned stairsteps (+0.145 energy vs. MLPPrior).",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig2_sprout_2d_and_attention.png",
        lower_third_title="INSIDE THE TRANSFORMER'S BRAIN",
        lower_third_sub="2D Boundary Geometry & Layer-3 Datapoint Attention on Checkerboard Q1 [0.65, 0.65]",
        spotlight_mode="fig2_split",
    ),
    ScriptChunk(
        chunk_id="b3_c2",
        beat=3,
        spoken=(
            "Even live on C-P-U in Sprout's Prior Forge, Layer-Three datapoint attention reveals why: "
            "Tree Prior focuses eighty-six point eight percent of its attention strictly inside the matching quadrant, "
            "compared to fifty-five point one percent radial spread for M-L-P Prior."
        ),
        caption="Live CPU Inference (<50 ms): Layer-3 attention focuses 86.8% inside Q1 (Tree) vs. 55.1% radial (MLP).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab1_forge",
        clip_offset_s=0.5,
    ),
    # --- Beat 4: The Causal Smoking Gun — 4.64x Layer-2 Gating & Rotation Collapse (~32s) ---
    ScriptChunk(
        chunk_id="b4_c1",
        beat=4,
        spoken=(
            "Next, we injected up to ten Gaussian noise columns across nineteen real Open M-L datasets. "
            "Tree Prior cuts accuracy loss nearly in half, driven by a spontaneous four-point-six-four-X "
            "feature-gating circuit in Layer Two."
        ),
        caption="19 OpenML tables (k=10 noise): TreePrior cuts loss nearly in half (+1.71 pp, p = 0.0004) · 4.64x L2 gating.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig3_causal_noise_gating.png",
        lower_third_title="THE CAUSAL SMOKING GUN",
        lower_third_sub="Noise Immunity (p = 0.0004) · 4.64x Layer-2 Gating · Haar Rotation Collapse (d = 1.49)",
        spotlight_mode="three_panel",
    ),
    ScriptChunk(
        chunk_id="b4_c2",
        beat=4,
        spoken=(
            "Now the causal smoking gun: rotate those noisy features with a random orthogonal Haar matrix. "
            "Tree Prior's advantage collapses by two point four eight points across eleven of thirteen datasets with zero reversals, "
            "proving internalized axis-aligned splitting."
        ),
        caption="Noise × Haar Rotation Collapse: Tree−MLP flips +0.64 → −1.84 pp (−2.48 pp, d = 1.49, p = 0.00073, 11/13).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab2_causal",
        clip_offset_s=0.5,
        chime_at_s=3.4,
    ),
    # --- Beat 5: PriorFuse In-Context Geometry Switching (~26s) ---
    ScriptChunk(
        chunk_id="b5_c1",
        beat=5,
        spoken=(
            "Can a fifty-fifty hybrid actually switch geometry in-context? "
            "On four hundred held-out pure tables, Hybrid Prior flips its K-L allegiance dynamically "
            "between fifty and one hundred context rows."
        ),
        caption="PriorFuse Probe (400 tables): HybridPrior flips KL allegiance between n = 50 and n = 100 context rows.",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig4_priorfuse_bma_switching.png",
        lower_third_title="PRIORFUSE IN-CONTEXT GEOMETRY SWITCHING",
        lower_third_sub="Variable eval_pos Unlocks Bayesian Model Averaging Across Smooth & Axis-Aligned Worlds",
        spotlight_mode="lr_split",
    ),
    ScriptChunk(
        chunk_id="b5_c2",
        beat=5,
        spoken=(
            "Extending training to four thousand steps sharpens Bayesian model averaging even further, "
            "driving specialist regret below zero on both pure M-L-P and pure Tree domains."
        ),
        caption="Hybrid @ 4,000 steps drives specialist regret negative on both domains (−0.0207 MLP, −0.0013 Tree).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab3_openml",
        clip_offset_s=0.5,
    ),
    # --- Beat 6: Honest 28-Dataset Real OpenML Verdict (~30s) ---
    ScriptChunk(
        chunk_id="b6_c1",
        beat=6,
        spoken=(
            "Staying brutally honest on twenty-eight clean real Open M-L datasets: pure Tree Prior is not a free lunch. "
            "Clean tree-favored gains are modest and non-significant, while smooth tables suffer a real one point one five point tax."
        ),
        caption="Honest Clean-Data Verdict: Reg A +0.49 pp (p = 0.54, n.s.); Reg B pure-Tree tax −1.15 pp (p_holm = 0.017).",
        pause_after_s=0.26,
        visual_kind="figure",
        visual_target="assets/figures/fig5_openml28_honest_verdict.png",
        lower_third_title="HONEST 28-DATASET OPENML VERDICT",
        lower_third_sub="Dataset-Level Paired Means (Zero Pseudoreplication) · What Was Confirmed & Falsified",
        spotlight_mode="three_panel",
    ),
    ScriptChunk(
        chunk_id="b6_c2",
        beat=6,
        spoken=(
            "The practical takeaway is clear: never replace an M-L-P prior with pure trees—mix them. "
            "Hybrid fifty-fifty recovers the full smooth tax, delivers the lowest five-seed disagreement, "
            "and wins overall ensemble A-U-R-O-C across all twenty-eight datasets."
        ),
        caption="HybridPrior 50/50 wins #1 5-seed AUROC (0.8420 @256 / 0.8488 @full) & lowest JSD (0.00824 bits).",
        pause_after_s=0.62,
        visual_kind="app_clip",
        visual_target="tab3_openml",
        clip_offset_s=13.0,
    ),
    # --- Beat 7: Shared Weights & One-Command Reproduction (~16s) ---
    ScriptChunk(
        chunk_id="b7_c1",
        beat=7,
        spoken=(
            "All three trained checkpoints live right in the weights folder at just four megabytes total. "
            "Run make verify or launch Sprout's Prior Forge locally with zero A-P-I keys, "
            "and inspect every neuron yourself."
        ),
        caption="Shared Weights (4.14 MB) · Zero API Keys · OMP_NUM_THREADS=1 make verify & make dashboard.",
        pause_after_s=OUTRO_TAIL_S,
        visual_kind="outro_card",
        visual_target="outro_card",
    ),
]


def export_script_artifacts() -> dict:
    total_words = sum(len(c.spoken.split()) for c in SCRIPT_CHUNKS)
    total_pauses = INTRO_SILENCE_S + sum(c.pause_after_s for c in SCRIPT_CHUNKS)
    est_120 = (total_words / 120.0) * 60.0 + total_pauses
    est_130 = (total_words / 130.0) * 60.0 + total_pauses

    manifest = {
        "instruct": INSTRUCT,
        "intro_silence_s": INTRO_SILENCE_S,
        "outro_tail_s": OUTRO_TAIL_S,
        "total_chunks": len(SCRIPT_CHUNKS),
        "total_words": total_words,
        "total_pause_s": round(total_pauses, 2),
        "estimated_duration_120wpm_s": round(est_120, 1),
        "estimated_duration_130wpm_s": round(est_130, 1),
        "beats_meta": BEATS_META,
        "chunks": [asdict(c) for c in SCRIPT_CHUNKS],
    }

    tmp_dir = ROOT / "exports" / "render_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "script_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    lines = [
        "# Door 22 Walkthrough Video Script — TreePrior-nanoTabPFN (`Qwen3-TTS Ryan` Documentary Cut)",
        "",
        f"- **Target Pacing:** Natural Documentary (`1.03x` Ryan) | **Spoken Words:** {total_words} | "
        f"**Pauses + 1.35s Resolution Tail:** {total_pauses:.2f}s | **Estimated Runtime:** ~{est_120:.0f}–{est_130:.0f}s (~3:10)",
        f"- **Voice Direction (`instruct`):** `{INSTRUCT}`",
        "- **Editorial Style:** Native `1920×1080` `30 fps` 2D boundary-evolution MP4, `2×` supersampled Ken Burns drift + progressive panel spotlights across `fig1..fig6`, framed `1740×820` Playwright demos of Sprout's Prior Forge, `3 px` animated emerald bottom hairline + chapter ticks, fade-in/out lower-thirds, warm `420 Hz` low-pass `Cmaj9→Am9→Fmaj9→G6sus4` underscore, and `-14 LUFS` EBU R128 mastering.",
        "",
        "---",
        "",
    ]
    cur_beat = None
    for c in SCRIPT_CHUNKS:
        if c.beat != cur_beat:
            cur_beat = c.beat
            lines.append(f"## Beat {c.beat}: {BEATS_META[c.beat]}")
            lines.append("")
        pause_tag = f"[OUTRO TAIL {c.pause_after_s:.2f}s]" if c.chunk_id == "b7_c1" else (
            f"[BEAT {c.pause_after_s:.2f}s]" if c.pause_after_s >= 0.5 else f"[PAUSE {c.pause_after_s:.2f}s]"
        )
        lines.append(f"### `{c.chunk_id}` — `{c.visual_kind}:{c.visual_target}`")
        lines.append(f"- **Spoken:** {c.spoken} `{pause_tag}`")
        lines.append(f"- **Caption:** `{c.caption}`")
        if c.lower_third_title:
            lines.append(f"- **Lower-Third (3.8s fade):** `{c.lower_third_title}` — *{c.lower_third_sub}*")
        if c.spotlight_mode:
            lines.append(f"- **Editorial Motion:** 2x supersampled drift + `{c.spotlight_mode}` progressive spotlight")
        lines.append("")

    doc_path = ROOT / "docs" / "video_script.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text("\n".join(lines).rstrip() + "\n")
    return manifest


if __name__ == "__main__":
    m = export_script_artifacts()
    print(json.dumps({k: v for k, v in m.items() if k != "chunks"}, indent=2))
