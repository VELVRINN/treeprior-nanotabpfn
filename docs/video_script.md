# Door 22 Walkthrough Video Script — TreePrior-nanoTabPFN (`Qwen3-TTS Ryan` Documentary Cut)

- **Walkthrough Video (YouTube):** https://youtu.be/SIaK6QivLRY
- **Public Repository:** https://github.com/VELVRINN/treeprior-nanotabpfn
- **Target Pacing:** Natural Documentary (`1.065x` Ryan, `3:30` final cut) | **Spoken Words:** 418 | **Pauses + 1.35s Resolution Tail:** 6.93s | **Final Runtime:** `209.73 s` (`3:30`)
- **Voice Direction (`instruct`):** `Calm, warm, confident male tech explainer speaking at a steady unhurried pace with natural pauses, clear articulation, and friendly energy.`
- **Editorial Style:** Native `1920×1080` `30 fps` 2D boundary-evolution MP4, `2×` supersampled Ken Burns drift + progressive panel spotlights across `fig1..fig6`, framed `1740×820` Playwright demos of Sprout's Prior Forge, `3 px` animated emerald bottom hairline + chapter ticks, fade-in/out lower-thirds, warm `420 Hz` low-pass `Cmaj9→Am9→Fmaj9→G6sus4` underscore, and `-14 LUFS` EBU R128 mastering.

---

## Beat 1: 01 · Sprout's Question

### `b1_c1` — `evo_clip:exports/render_tmp/sprout_evolution_1080p.mp4`
- **Spoken:** Sprout asked a deceptively simple question: how does a synthetic prior actually shape a tabular foundation model's brain? Here is the exact same three-hundred-fifty-six-thousand-parameter nano Tab P-F-N architecture, trained on zero real data. `[PAUSE 0.26s]`
- **Caption:** `Exact same 356,066-param nanoTabPFN backbone · Trained strictly on synthetic tables (0 real rows).`
- **Lower-Third (3.8s fade):** `TREEPRIOR-NANOTABPFN · ADVENT OF TABPFN-4 DOOR 22` — *Same 356,066-Param Transformer · Same p(X) · Only the Synthetic Prior Changes*

### `b1_c2` — `evo_clip:exports/render_tmp/sprout_evolution_1080p.mp4`
- **Spoken:** Change only the prior equations from smooth neural nets to oblivious decision trees, and watch the left model learn curved boundaries while the right snaps into crisp orthogonal stairsteps. `[BEAT 0.62s]`
- **Caption:** `MLPPrior learns smooth curves; TreePrior snaps into axis-aligned stairsteps; HybridPrior blends both.`

## Beat 2: 02 · Zero-Confounder Audit

### `b2_c1` — `figure:assets/figures/fig1_zero_confounder_audit.png`
- **Spoken:** Before comparing priors, we had to eliminate a silent trap. Uncalibrated naive trees collapse into single-class tables forty percent of the time and carry a hidden difficulty mismatch. `[PAUSE 0.26s]`
- **Caption:** `Uncalibrated Naive Tree collapses 40.4% (134/500 train splits) with 2.44x entropy mismatch vs. Naive MLP.`
- **Lower-Third (3.8s fade):** `ZERO-CONFOUNDER PRE-TRAINING AUDIT` — *500 Audited Tables per Prior · Shared Split-RNG p(X) + 22-Step Probit Bisection*
- **Editorial Motion:** 2x supersampled drift + `lr_split` progressive spotlight

### `b2_c2` — `figure:assets/figures/fig6_nanotabpfn_mechanism_blueprint.png`
- **Spoken:** Using split-stream shared covariates and twenty-two-step probit bisection, we lock every prior to exact zero point eight five Bayes accuracy and zero collapse, then train fifteen full checkpoints across five seeds. `[BEAT 0.62s]`
- **Caption:** `Calibrated priors lock A* = 0.85000 ± 0.00000 (0.0% collapse) · 15 checkpoints trained across 5 seeds.`
- **Editorial Motion:** 2x supersampled drift + `blueprint_cols` progressive spotlight

## Beat 3: 03 · Inside the Brain

### `b3_c1` — `figure:assets/figures/fig2_sprout_2d_and_attention.png`
- **Spoken:** Look inside the trained weights on a forty-five-degree rotated checkerboard. M-L-P Prior tracks the diagonal cleanly, while Tree Prior hallucinates stairsteps, raising axis-alignment energy by zero point one four five. `[PAUSE 0.26s]`
- **Caption:** `45°-Rotated Checkerboard: TreePrior hallucinates axis-aligned stairsteps (+0.145 energy vs. MLPPrior).`
- **Lower-Third (3.8s fade):** `INSIDE THE TRANSFORMER'S BRAIN` — *2D Boundary Geometry & Layer-3 Datapoint Attention on Checkerboard Q1 [0.65, 0.65]*
- **Editorial Motion:** 2x supersampled drift + `fig2_split` progressive spotlight

### `b3_c2` — `app_clip:tab1_forge`
- **Spoken:** Even live on C-P-U in Sprout's Prior Forge, Layer-Three datapoint attention reveals why: Tree Prior focuses eighty-six point eight percent of its attention strictly inside the matching quadrant, compared to fifty-five point one percent radial spread for M-L-P Prior. `[BEAT 0.62s]`
- **Caption:** `Live CPU Inference (<50 ms): Layer-3 attention focuses 86.8% inside Q1 (Tree) vs. 55.1% radial (MLP).`

## Beat 4: 04 · 4.64x Causal Gating

### `b4_c1` — `figure:assets/figures/fig3_causal_noise_gating.png`
- **Spoken:** Next, we injected up to ten Gaussian noise columns across nineteen real Open M-L datasets. Tree Prior cuts accuracy loss nearly in half, driven by a spontaneous four-point-six-four-X feature-gating circuit in Layer Two. `[PAUSE 0.26s]`
- **Caption:** `19 OpenML tables (k=10 noise): TreePrior cuts loss nearly in half (+1.71 pp, p = 0.0004) · 4.64x L2 gating.`
- **Lower-Third (3.8s fade):** `THE CAUSAL SMOKING GUN` — *Noise Immunity (p = 0.0004) · 4.64x Layer-2 Gating · Haar Rotation Collapse (d = 1.49)*
- **Editorial Motion:** 2x supersampled drift + `three_panel` progressive spotlight

### `b4_c2` — `app_clip:tab2_causal`
- **Spoken:** Now the causal smoking gun: rotate those noisy features with a random orthogonal Haar matrix. Tree Prior's advantage collapses by two point four eight points across eleven of thirteen datasets with zero reversals, proving internalized axis-aligned splitting. `[BEAT 0.62s]`
- **Caption:** `Noise × Haar Rotation Collapse: Tree−MLP flips +0.64 → −1.84 pp (−2.48 pp, d = 1.49, p = 0.00073, 11/13).`

## Beat 5: 05 · PriorFuse Switching

### `b5_c1` — `figure:assets/figures/fig4_priorfuse_bma_switching.png`
- **Spoken:** Can a fifty-fifty hybrid actually switch geometry in-context? On four hundred held-out pure tables, Hybrid Prior flips its K-L allegiance dynamically between fifty and one hundred context rows. `[PAUSE 0.26s]`
- **Caption:** `PriorFuse Probe (400 tables): HybridPrior flips KL allegiance between n = 50 and n = 100 context rows.`
- **Lower-Third (3.8s fade):** `PRIORFUSE IN-CONTEXT GEOMETRY SWITCHING` — *Variable eval_pos Unlocks Bayesian Model Averaging Across Smooth & Axis-Aligned Worlds*
- **Editorial Motion:** 2x supersampled drift + `lr_split` progressive spotlight

### `b5_c2` — `app_clip:tab3_openml`
- **Spoken:** Extending training to four thousand steps sharpens Bayesian model averaging even further, driving specialist regret below zero on both pure M-L-P and pure Tree domains. `[BEAT 0.62s]`
- **Caption:** `Hybrid @ 4,000 steps drives specialist regret negative on both domains (−0.0207 MLP, −0.0013 Tree).`

## Beat 6: 06 · Honest 28-DS Verdict

### `b6_c1` — `figure:assets/figures/fig5_openml28_honest_verdict.png`
- **Spoken:** Staying brutally honest on twenty-eight clean real Open M-L datasets: pure Tree Prior is not a free lunch. Clean tree-favored gains are modest and non-significant, while smooth tables suffer a real one point one five point tax. `[PAUSE 0.26s]`
- **Caption:** `Honest Clean-Data Verdict: Reg A +0.49 pp (p = 0.54, n.s.); Reg B pure-Tree tax −1.15 pp (p_holm = 0.017).`
- **Lower-Third (3.8s fade):** `HONEST 28-DATASET OPENML VERDICT` — *Dataset-Level Paired Means (Zero Pseudoreplication) · What Was Confirmed & Falsified*
- **Editorial Motion:** 2x supersampled drift + `three_panel` progressive spotlight

### `b6_c2` — `app_clip:tab3_openml`
- **Spoken:** The practical takeaway is clear: never replace an M-L-P prior with pure trees—mix them. Hybrid fifty-fifty recovers the full smooth tax, delivers the lowest five-seed disagreement, and wins overall ensemble A-U-R-O-C across all twenty-eight datasets. `[BEAT 0.62s]`
- **Caption:** `HybridPrior 50/50 wins #1 5-seed AUROC (0.8420 @256 / 0.8488 @full) & lowest JSD (0.00824 bits).`

## Beat 7: 07 · Shared Weights & Repro

### `b7_c1` — `outro_card:outro_card`
- **Spoken:** All three trained checkpoints live right in the weights folder at just four megabytes total. Run make verify or launch Sprout's Prior Forge locally with zero A-P-I keys, and inspect every neuron yourself. `[OUTRO TAIL 1.35s]`
- **Caption:** `Shared Weights (4.14 MB) · Zero API Keys · OMP_NUM_THREADS=1 make verify & make dashboard.`
