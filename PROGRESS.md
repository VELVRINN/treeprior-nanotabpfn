# PROGRESS.md — Advent of TabPFN-4 Door 22 (`TreePrior-nanoTabPFN`)

## Goal
Build **TreePrior-nanoTabPFN**: a rigorous, zero-confounder structural inductive bias study training the exact `356,066`-parameter `automl/nanoTabPFN` (`arXiv:2511.03634`) backbone from scratch on calibrated `MLPPrior`, `TreePrior` (oblivious decision-tree ensemble), and `HybridPrior` (50/50), evaluated across a balanced 28-dataset OpenML benchmark suite (Regime A tree-favored vs. Regime B smooth/linear) and mechanistic attention probes.

## Constraints
- **Zero TabPFN API Spend:** Spend **`0` TabPFN API credits** across the entire Door 22 project; never import or call `tabpfn_client`.
- **Zero Local Compute (Hard User Rule):** NEVER run PyTorch/MPS/CPU training or smoke tests on the MacBook (it lags the 8 GB M2). Run ALL training, smoke tests, and heavy compute on **Kaggle Cloud** via `kaggle kernels push` (`is_private: true`). Local laptop is strictly limited to lightweight file editing, `py_compile`, `make audit-secrets`, tiny `< 5 s` unit checks, and downloading `< 1 MB` JSON/weight results.
- **Data & Checkpoint Hygiene:** Keep all raw OpenML downloads strictly inside gitignored `data/openml_cache/`; lightweight `< 1.5 MB` checkpoints under `weights/*.pt` may be tracked.
- **Isolation:** Keep `~/Desktop/advent_door08_thinking/`, `~/Desktop/advent_door10_tinsel/`, `~/Desktop/advent_door15_tabpfn_rel_pp/`, `~/Desktop/advent_door17_aeropfn/`, and `~/Desktop/prior labs/` completely untouched.
- **Stop Rule:** Complete Phase 3 (walkthrough video, YouTube thumbnail, local git init/commit, and fresh-clone `make verify`), and **STOP before adding a GitHub remote or running `git push`**.

## Done
- Scaffolded `~/Desktop/advent_door22_treeprior_nanotabpfn/` directory tree, `.gitignore`, `pyproject.toml`, `Makefile`, Python 3.12 `.venv`, and `PROGRESS.md`.
- Implemented exact `356,066`-parameter `automl/nanoTabPFN` backbone (`nanotabpfn_tree/model.py`, Apache-2.0 attribution) with inference-only `return_attention=True` (`L1–L3` feature & datapoint weights) and verified `col_perm_diff = 2.16e-7`, `train_perm_diff = 2.16e-7`, `test_perm_diff = 1.71e-7`, and `test_to_test_leak_diff = 0.0`.
- Built vectorized pure-PyTorch zero-confounder prior engine (`nanotabpfn_tree/priors.py`) and ran the 500-table calibration audit (`src/audit_priors.py` -> `results/eval/phase0_prior_audit.json`):
  - Fixed `A* = 0.85`: `MLPPrior`, `TreePrior`, and `HybridPrior` all achieved exact `0.85000 ± 0.00000` Oracle Bayes Accuracy (`max_bisection_abs_err = 0.0`), `0.5022–0.5047` class-1 balance, `0.4649–0.4659` bits entropy, `0.0%` collapse, `0` single-class train splits, and matched shared covariate eigenvalues (`top_eig ≈ 2.39–2.44`, `eff_rank ≈ 9.82–9.94`).
  - Training range `A* ~ U[0.75, 0.95]`: `0.8510–0.8542` Bayes acc, `0.4971–0.5027` class-1 balance, `0.0%` collapse.
  - Uncalibrated controls reproduced the silent confounder trap: `Naive MLP` (`0.9743` acc, `0.0836` bits, `7.4%` collapse) vs `Naive Tree` (`0.9372` acc, `0.2041` bits, `40.4%` collapse, `134/500` single-class train splits).
  - Classical separability (`60` fresh tables): `LGBM - LogReg = +0.0631` on `TreePrior` (`0.7631 vs 0.7000`) vs `-0.0105` on `MLPPrior` (`0.8512 vs 0.8616`) and `+0.0276` on `HybridPrior`.
- Curated & classically audited all 28 OpenML datasets (`nanotabpfn_tree/data_suite.py`, `src/prepare_openml_suite.py` -> `results/data_manifest/openml_28_manifest.json`, all 28 primary IDs verified, cached strictly under gitignored `data/openml_cache/`):
  - Regime A (14) vs Regime B (14) balanced on feature count (`median 8.0 vs 8.0, p = 0.7642`), minority rate (`median 0.3614 vs 0.3456, p = 1.0000`), and sample size (`p = 0.1027`), with `13` purely numeric (`n_cat=0`) and `19` noise-envelope (`d <= 10`) datasets.
  - Empirical classical $\Delta_{\text{tree}}$ cleanly separates Regime A from Regime B: `matched_256` (`+0.0049` [9/14 > 0] vs `-0.0147` [3/14 > 0], `p = 0.0456`); `full_train` (`+0.0050` [8/14 > 0] vs `-0.0126` [1/14 > 0], `p = 0.0243`).
- Executed 100-step smoke test & 25-step CPU vs CUDA parity check on **Kaggle Cloud Tesla T4** (`avioon/tabpfn-4-door-22-phase-0-smoke-t4-roofline` -> `results/eval/phase0_smoke_test.json`):
  - 25-step CPU vs T4 loss parity: `max_abs_loss_diff = 1e-6`, `mean_abs_loss_diff = 0.0`.
  - 100-step T4 timing (`B=32, N∈[64,256], F∈[4,20]`): `19.04 s` (`162.5 ms/step` median, `190.1 ms/step` mean, `4.25 GB` peak VRAM) -> projects `4.1–4.8 min` per `1,500`-step run, `6.8–7.9 min` per `2,500`-step run, and `61–71 min` for all `9` full runs (`3 priors × 3 seeds`) on a single T4 (`0` laptop compute).
- Verified `OMP_NUM_THREADS=1 make verify` and `make audit-secrets` (`0` warnings, `0` secrets, `0` TabPFN API calls).
- Completed **Phase 1: 15-Checkpoint Multi-Seed Pretraining (`3 Priors × 5 Seeds`) + 28-Dataset OpenML & 5-Mechanistic-Probe Suite (`0` TabPFN API calls, `0` heavy local compute):**
  - Locked split-RNG shared covariates (`cov_gen` vs `func_gen`) in `nanotabpfn_tree/priors.py` (`0.0` max diff in `X`, `active_mask`, `A*`, `(N, F, sep)` across all 3 priors per seed) and added `weights/all_seeds/` to `.gitignore`.
  - **Stage 1A Pretraining:** Trained `mlp_prior` (5 seeds, Kaggle `2× T4`, `29.9 min`, `loss@2500 = 0.5270`, `breast_cancer` 5-fold AUROC **`0.9935 ± 0.0031`** vs `0.9584` reference, fast-1500 `0.9934 ± 0.0035`) and `tree_prior` (5 seeds, Kaggle `2× T4`, `31.1 min`, `loss@2500 = 0.6325`) on Kaggle Cloud; after Kaggle hit its 30.00 hr/week GPU cap, completed `hybrid_50_50` (5 seeds + `4,000`-step `s0`, `loss@2500 = 0.5890`, `loss@4000 = 0.5759`) and Stage 1B on Colab `Tesla T4` (`door22-p1-t4b`, terminated cleanly with `No active sessions found`). Zero skipped non-finite batches across all 15 runs.
  - **Stage 1B 28-Dataset OpenML Results (`results/eval/phase1_openml_28.json`):**
    - `matched_256` AUROC: Full 28 `MLP 0.8331 / Tree 0.8299 / Hyb 0.8331`; Regime A `MLP 0.7921 / Tree 0.7969 (+0.0049, p=0.54, 7W/2T/5L; L2O +0.0089) / Hyb 0.7949`; Regime B `MLP 0.8741 / Tree 0.8629 (-0.0112, p_holm=0.0405, 1W/6T/7L) / Hyb 0.8713 (Hyb vs Tree +0.0084, p_holm=0.0121)`.
    - `full_train` AUROC: Full 28 `MLP 0.8398 / Tree 0.8352 / Hyb 0.8404`; Regime A `MLP 0.8021 / Tree 0.8045 / Hyb 0.8051`; Regime B `MLP 0.8774 / Tree 0.8659 (-0.0115, p_holm=0.0171) / Hyb 0.8757 (Hyb vs Tree +0.0097, p_holm=0.0070)`.
    - 5-seed ensemble AUROC: **`HybridPrior` wins BOTH tracks** (`0.8420` vs `MLP 0.8395` / `Tree 0.8376` @ 256; `0.8488` vs `0.8460` / `0.8447` @ full) with lowest 5-seed JSD (`0.00865 / 0.00824` bits) and `-0.0040..-0.0046` Log-Loss amortization reduction.
  - **Stage 1B 5 Mechanistic Probes (`results/eval/phase1_mechanistic_probes.json`, `phase1_sprout_grids.npz`):**
    - Probe 1 (Haar Rotation, 13 num × 10 Q): `LogReg 0.0000 < MLPCls +0.0017 < MLPPrior +0.0040 < Hybrid +0.0063 < TreePrior +0.0109 < RF +0.0178 < LGBM +0.0201` (`Tree−MLP` drop `+0.0069`, `p=0.414`).
    - Probe 2 (Noise Injection, 19 `d<=10` + L1–L3 Attn + Collapse): At `k=10`, `TreePrior` cuts degradation nearly in half (`-0.0193` vs `MLP -0.0364`, **`+0.0171, p = 0.0004`**); L2 Feature Attention Ratio = **`4.641×`** (`Tree`) vs **`1.018×`** (`MLP`); Noise×Rotation (`k=5` + Haar $Q$) collapses `Tree−MLP` from **`+0.0064 → -0.0184`** (**`Δ = -0.0248, d = 1.49, p = 0.000732, 11W/2T/0L`**).
    - Probe 3 (Smoothness & 2D Roughness): Gaussian smoothing monotonically widens `MLP > Tree` (`-0.0039 → -0.0096`); Checkerboard Q1 L3 datapoint attention concentrates **`86.8%`** inside Q1 (`Tree`) vs **`55.1%`** (`MLP`) and `77.3%` (`Hybrid`); 45°-rotated checkerboard axis energy `0.7686` (`Tree`) vs `0.6236` (`MLP`).
    - Probe 4 (PriorFuse Switching): `Hybrid-2500` stays `3.2×` closer in KL to `MLP` on pure-MLP (`0.0083 vs 0.0265`) and crosses over on pure-Tree (`n=50→100`) to `KL→Tree 0.0088 < KL→MLP 0.0108` while cutting regret `4.3×` (`+0.0216 → +0.0051`); `Hybrid-4000` achieves negative regret (`-0.0207` on MLP, `-0.0013` on Tree at `n=140`).
    - Probe 5 (Off-Support JSD): `MLPPrior` JSD jumps `+46%` on irregular Regime A vs smooth Regime B (`0.01136 vs 0.00779` bits); Spearman $\rho(\Delta_{\text{tree}}, \text{JSD}_{\text{Tree}}-\text{JSD}_{\text{MLP}}) = -0.330$ (`p=0.085` @ full).
  - Saved 3 canonical Seed-0 checkpoints in `weights/` (`4.14 MB` total), wrote `tests/test_phase1.py`, and verified `OMP_NUM_THREADS=1 make verify` (`9 passed`, `0` warnings).
- Completed **Phase 2 Packaging Sprint (`0` TabPFN API calls, `0` cloud GPU runs, `0` heavy local training):**
  - Built looping 2D learning-evolution hero GIF (`src/make_sprout_gif.py` -> `assets/clips/sprout_boundary_evolution.gif`, `960×360`, `1,348 KiB < 1.5 MB`), visually inspected 2 frames via `read_file`, and removed temp preview frames.
  - Built 6 publication-grade 300-DPI dark-slate figures (`src/make_figures.py` -> `assets/figures/fig1..fig6.png`), visually inspected all 6 via `read_file`, fixed 3 minor label overlaps, and re-verified all updated PNGs.
  - Built `.streamlit/config.toml` and 4-tab interactive "Sprout's Prior Forge" app (`app/sprout_lab_app.py`) with live `< 50 ms` CPU forward passes + Layer-3 attention maps on our 3 tracked `weights/*_s0.pt` checkpoints (zero `openml_cache` / `tabpfn_client` imports, `width="stretch"`).
  - Authored `README.md`, minimal `requirements.txt`, `tests/test_phase2_app.py` (including headless `AppTest` live-inference transitions), and updated `Makefile` (`figures`, `verify`, `dashboard`, `.streamlit/` scanned in `audit-secrets`).
- Completed **Phase 3: Documentary `Ryan` Walkthrough Video + YouTube Thumbnail + Zero-Key Local Git Staging (`0` TabPFN API calls, `0` active Colab sessions):**
  - Authored 7-beat ~135 WPM documentary script (`src/video_script.py` -> `docs/video_script.md`, `418` words, 13 chunks) and ran one brief Colab T4 TTS pass (`door22-tts`, `Qwen3-TTS-12Hz-1.7B-CustomVoice`, Speaker `Ryan`), downloaded WAVs to gitignored `exports/audio_ryan/`, and terminated Colab immediately (`No active sessions found`).
  - Built & mastered documentary-grade 1080p walkthrough (`src/render_walkthrough_video.py` -> gitignored `exports/treeprior_nanotabpfn_door22.mp4`): `68.50 MB`, `209.73 s` (`3:30`), `1920×1080` `30 fps` H.264 High (`yuv420p`, `+faststart`), `48 kHz` stereo AAC `192 kbps`, `av_sync_delta_s = 0.0000 s`, EBU R128 `-14.5 LUFS` / `LRA 3.7 LU` / True Peak `-1.6 dBFS`, smooth tail decay (`-14.60 → -47.53 dB`), native `1080p` `30 fps` Sprout boundary animation, `2×` supersampled Ken Burns + panel spotlights (`fig1..fig6`), framed `1740×820` Playwright app recordings (`tab1_forge`, `tab2_causal`, `tab3_openml`), visually audited via 43-frame 5s contact sheet (`audit_after_cs.png`) and 6 full-res QA frames (`qa1..qa6`).
  - Built matching YouTube thumbnail (`src/make_thumbnail.py` -> `assets/thumbnail_door22.png`, `1280×720`, `620.5 KiB < 2 MB`, bottom-right `160×60` safe zone clear), visually verified at full `1280×720` and temporary `320×180` mobile preview (temp file removed), and added thumbnail validation to `tests/test_phase2_app.py`.
  - Verified local `OMP_NUM_THREADS=1 make verify`, initialized local `git` on `main` (`Nishant bhati`, `VELVRINN@users.noreply.github.com`), and verified a true fresh clone in `/tmp/treeprior_clone_test` (zero `.env`, zero `data/openml_cache/`, zero `weights/all_seeds/`).
- Published **Advent of TabPFN-4 Door 22 (`TreePrior-nanoTabPFN`)**:
  - **YouTube Walkthrough (3:30, 1080p):** https://youtu.be/SIaK6QivLRY
  - **Public GitHub Repository:** https://github.com/VELVRINN/treeprior-nanotabpfn

## In progress
- None (Door 22 submission complete and live).

## Decisions
- Match `automl/nanoTabPFN` (`arXiv:2511.03634`, Apache-2.0) architecture verbatim (`embedding_size=96`, `num_attention_heads=4`, `mlp_hidden_size=192`, `num_layers=3`, `num_outputs=2` -> `356,066` trainable params) with inference-only `return_attention=True` instrumentation that adds zero parameters and zero training overhead.
- Enforce exact 6-step per-dataset zero-confounder calibration (shared covariates $p(X)$, quantile centering + unit standardization, 16-step vectorized probit bisection matching exact Oracle Bayes Accuracy $A^*$, and dual-class train guarantee) across `MLPPrior`, `TreePrior`, and `HybridPrior`.

## Known bugs / Blockers
- None.

## Next step
- Submission complete and verified live; wait for user instructions for any next Advent door or follow-up.
