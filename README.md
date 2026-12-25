# TreePrior-nanoTabPFN: How the Synthetic Prior Shapes a Tabular Foundation Model's Brain

> **Advent of TabPFN-4 · Door 22 ("Train Your Own nanoTabPFN")** · *Built with PriorLabs-TabPFN* · Author: **Nishant bhati**

[![Watch the 3:30 TreePrior-nanoTabPFN Walkthrough on YouTube](assets/thumbnail_door22.png)](https://youtu.be/SIaK6QivLRY)

- **Walkthrough Video (YouTube, 1080p):** https://youtu.be/SIaK6QivLRY
- **Public Repository:** https://github.com/VELVRINN/treeprior-nanotabpfn

![Sprout's 2D Boundary Evolution: MLPPrior vs. TreePrior vs. HybridPrior across steps 0 to 2,500 on Axis-Aligned and 45-degree Rotated Checkerboard](assets/clips/sprout_boundary_evolution.gif)

---

### What Did We Change, Why, and How Did It Compare to the Baseline?

> **For Sprout (and any ML researcher curious how TabPFN works):** A Tabular Prior-Data Fitted Network (TabPFN) never trains on your dataset with gradient descent — it learns an entire learning algorithm *in-context* by practicing on tens of thousands of synthetic datasets generated from a **prior**. Change the prior, and you change what the exact same neural network thinks a tabular pattern looks like.

1. **What We Kept Strictly Identical (Zero-Confounder Control):**
   - Exact **`356,066`-parameter `automl/nanoTabPFN`** backbone (`embedding_size=96`, `4` heads, `mlp_hidden_size=192`, `3` layers, `2` outputs, Apache-2.0 attribution to `arXiv:2511.03634`) with **exact `0.0` test-to-test leakage** and `< 2.2e-7` row/column permutation invariance.
   - Exact **`AdamWScheduleFree(lr=4e-3, weight_decay=0.0, warmup_steps=250)`**, `fp32`, `batch_size=32`, `2,500` steps (`80,000` synthetic tables/run), across **`5` independent seeds per prior (`15` checkpoints total)** plus Seed-0 step snapshots `{0, 250, 1000, 2500}` and a `4,000`-step Hybrid extension.
   - **Bit-identical covariates $p(X)$ (`0.0` max diff per seed)** via split-RNG streams (AR(1) correlated Gaussian $\rho \sim U[0, 0.7]$ + `0–3` shared noise columns) and **22-step vectorized probit bisection** locking exact Oracle Bayes Accuracy ($A^* = 0.85000 \pm 0.00000$, `0.0%` class collapse).
2. **What We Changed (Only the Prior Function $f_{\text{raw}}(X)$):**
   - **Baseline — `MLPPrior` (`mlp_scm`):** Smooth 2–3 layer `tanh`/`GELU`/`SiLU` neural SCM (`breast_cancer` 5-fold AUROC **`0.9935 ± 0.0031`** vs. `0.9584` `arXiv:2511.03634` reference).
   - **Intervention — `TreePrior` (`tree_scm`):** Pure vectorized PyTorch **Oblivious Decision-Tree Ensemble** (`4–16` trees, depth `2–5`, empirical quantile splits, i.i.d. $\mathcal{N}(0, 1)$ leaves).
   - **Mixture — `HybridPrior` (`hybrid_50_50`):** Dataset-level `Bernoulli(0.5)` mixture letting the transformer infer *in-context* whether each new table is smooth or axis-aligned.
3. **What Happened (The Honest Headline):**
   - **Strong Mechanistic & Causal Proof (`p = 0.0003–0.0007`):** Training on oblivious trees causes the exact same transformer to spontaneously wire a **`4.64×` Layer-2 feature-gating circuit** (vs. `1.02×` in `MLPPrior`) that **cuts noise-feature degradation nearly in half (`+1.71 pp` retention at `k=10`, `p = 0.0004`)**, concentrates **`86.8%`** of Layer-3 datapoint attention inside the axis-aligned quadrant (vs. `55.1%` radial spread), and **causally collapses by `-2.48 pp` (`d = 1.49`, `p = 0.000732`, `11/13` datasets, `0` losses)** the moment Haar rotation mixes signal and noise across coordinates.
   - **Honest Clean-Data Falsification:** On **clean, uncorrupted** real OpenML tables, pure `TreePrior` only nudges ahead on tree-favored Regime A (`+0.49 pp, p = 0.54`, n.s.) while paying a statistically significant **smooth-regime tax** on Regime B (`-1.15 pp, p_holm = 0.0171`) and higher Log-Loss/ACE.
   - **Practical Winner — `HybridPrior (50/50)`:** Dynamically switches geometry in-context (PriorFuse KL crossover between `n=50→100` and negative regret at `4,000` steps), recovers the full smooth-regime tax (`p_holm = 0.0070`), achieves the **lowest 5-seed epistemic JSD (`0.00824` bits)**, wins **#1 overall 5-seed ensemble AUROC across all 28 OpenML datasets (`0.8420 @256` / `0.8488 @full`)**, and retains significant noise robustness (`p = 0.0017–0.0071`).

---

### 1. Shared Pretrained Weights Quickstart (`4.14 MB` Total — Zero API Keys, `< 50 ms` CPU)

All 3 canonical Seed-0 FP32 checkpoints are committed directly in [`weights/`](weights/) (`1.4 MB` each, exact `356,066` params):
- [`weights/mlp_prior_s0.pt`](weights/mlp_prior_s0.pt) — `MLPPrior` (`step 2,500`, `breast_cancer` 5-fold AUROC `0.9935`)
- [`weights/tree_prior_s0.pt`](weights/tree_prior_s0.pt) — `TreePrior` (`step 2,500`, `4.64×` Layer-2 noise gating)
- [`weights/hybrid_50_50_s0.pt`](weights/hybrid_50_50_s0.pt) — `HybridPrior 50/50` (`step 2,500`, Pareto-optimal mixture)

```python
from nanotabpfn_tree.model import NanoTabPFNClassifier

clf = NanoTabPFNClassifier.from_checkpoint("weights/hybrid_50_50_s0.pt", device="cpu")
clf.fit(X_train, y_train)                                      # zero gradient updates
probs = clf.predict_proba(X_test)                              # shape (N_test, 2), < 50 ms CPU
probs, attn_layers = clf.predict_proba(X_test, return_attention=True)  # Layer 1-3 (feat, dp) maps
```

```bash
# 0. Clone the public repository (zero API keys required)
git clone https://github.com/VELVRINN/treeprior-nanotabpfn.git && cd treeprior-nanotabpfn

# 1. Verify all invariants, cached audits, 6 figures, GIF, shared weights, and Streamlit AppTest (0 API tokens)
OMP_NUM_THREADS=1 make verify

# 2. Launch Sprout's Prior Forge interactive dashboard (live 2D CPU inference on all 3 tracked checkpoints!)
OMP_NUM_THREADS=1 make dashboard

# 3. Regenerate all 6 figures + looping hero GIF from cached JSON/NPZ outputs
OMP_NUM_THREADS=1 make figures
```

---

### 2. Why Zero-Confounder Calibration Matters (500-Table Audit)

Without explicit per-dataset difficulty matching, naive `Tree` and `MLP` priors leak massive silent confounders: our uncalibrated naive control shows `Naive Tree` collapsing into single-class tables **`40.4%`** of the time (`134/500` single-class train splits) with `2.44×` higher entropy than `Naive MLP` (`0.204` vs `0.084` bits). Our 6-step calibration eliminates every confounder (`0.000000` max bisection error) while preserving clean classical separability (`LightGBM - LogReg = +6.31 pp` on `TreePrior` vs `-1.05 pp` on `MLPPrior`).

| Prior (`500` tables, `N=128, F=12`) | Oracle Bayes Acc | Class-1 Rate | Cond. Entropy (bits) | Collapse (`<5%`) | 1-Class Train | LGBM − LogReg (`60` tbls) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Uncalibrated Naive MLP Control* | `0.9743 ± 0.0137` | `0.522 ± 0.266` | `0.0836` | `7.4%` | `10` | — |
| *Uncalibrated Naive Tree Control* | `0.9372 ± 0.0555` | `0.507 ± 0.386` | `0.2041` | **`40.4%`** | **`134`** | — |
| **Calibrated `MLPPrior` (`A*=0.85`)** | **`0.85000 ± 0.00000`** | `0.503 ± 0.035` | `0.4650` | **`0.0%`** | **`0`** | **`-1.05 pp`** (`0.851 vs 0.862`) |
| **Calibrated `TreePrior` (`A*=0.85`)** | **`0.85000 ± 0.00000`** | `0.502 ± 0.033` | `0.4649` | **`0.0%`** | **`0`** | **`+6.31 pp`** (`0.763 vs 0.700`) |
| **Calibrated `HybridPrior` (`A*=0.85`)** | **`0.85000 ± 0.00000`** | `0.505 ± 0.034` | `0.4659` | **`0.0%`** | **`0`** | **`+2.76 pp`** (`0.795 vs 0.767`) |

![500-Table Zero-Confounder Prior Calibration Audit](assets/figures/fig1_zero_confounder_audit.png)

---

### 3. How the Prior Shapes the Brain: 2D Geometry & Layer-3 Attention

On the exact same `356,066`-parameter architecture, `TreePrior` builds crisp axis-aligned partitions (`0.949` axis energy on checkerboard), hallucinates **`+0.145` stairstep energy** on `45°`-rotated diagonals (`0.769` vs `MLPPrior 0.624`), and concentrates **`86.8%`** of Layer-3 datapoint attention strictly inside the query's axis-aligned quadrant Q1 (vs. `55.1%` for `MLPPrior` and `77.3%` for `HybridPrior`).

![2D Probability Surfaces and Layer-3 Datapoint Attention Attribution](assets/figures/fig2_sprout_2d_and_attention.png)

---

### 4. The Causal Smoking Gun: Noise Immunity, `4.64×` Layer-2 Gating & Rotation Collapse

Appending `k ∈ {2, 5, 10}` Gaussian noise features across all **`19` in-envelope (`d <= 10`) OpenML datasets** reveals the strongest real-world inductive bias separation:
- At `k = 10`, **`TreePrior` cuts AUROC degradation nearly in half (`-1.93 pp` vs. `MLPPrior -3.64 pp`, `+1.71 pp` retention, `p = 0.0004`)**, rivaling `LightGBM (-1.34 pp)`; `HybridPrior` achieves `+0.65 pp` (`p = 0.0071`).
- Extracting Hu & Ghelichi feature attention at `k = 5` exposes the exact mechanism inside **Layer 2**: `TreePrior` achieves an **Informative/Noise Attention Ratio of `4.641×`** (`63.1%` info mass, `KL₂ = 5.81`) vs. **`MLPPrior 1.018×`** (noise-blind, `KL₂ = 6.84`).
- **Causal Proof (`Noise × Rotation Collapse`, `13` numeric datasets, `k=5` + Haar $Q \in O(d+5)$):** Mixing coordinates collapses `TreePrior` from `0.8348 → 0.8057` (`-2.91 pp`) while `MLPPrior` holds `0.8283 → 0.8240` (`-0.43 pp`), flipping `Tree − MLP` from **`+0.64 pp → -1.84 pp`** (**`-2.48 pp` collapse, `Cohen's d = 1.49`, `Wilcoxon p = 0.000732`, `11W / 2T / 0L`**).

![Noise Immunity, Layer 1-3 Gating Ratio, and Causal Rotation Collapse](assets/figures/fig3_causal_noise_gating.png)

---

### 5. PriorFuse In-Context Geometry Switching (`2,500` vs `4,000` Steps)

Evaluated on `200` unseen Pure-MLP + `200` unseen Pure-Tree tables across `n_train ∈ {10, 25, 50, 100, 140}`:
- On **Pure-MLP**, `Hybrid-2500` stays **`3.2×` closer in KL to `MLPPrior`** (`0.0083 vs 0.0265` bits at `n=140`).
- On **Pure-Tree**, `Hybrid-2500` **crosses over between `n=50` and `n=100`** (`KL→Tree 0.0088 < KL→MLP 0.0108` bits) while cutting specialist regret **`4.3×` (`+0.0216 → +0.0051`)**.
- Extending `Hybrid` Seed 0 to **`4,000` steps** drives specialist regret negative on **both** domains (**`-0.0207`** on Pure-MLP, **`-0.0013`** on Pure-Tree at `n=140`).

![PriorFuse KL Switching and Specialist Regret Decay](assets/figures/fig4_priorfuse_bma_switching.png)

---

### 6. Honest 28-Dataset Real OpenML Verdict & Epistemic JSD

All 28 public OpenML binary datasets (`14` Regime A tree-favored vs `14` Regime B smooth/linear, balanced on feature count `p = 0.764` & minority rate `p = 1.000`, empirically separated by classical $\Delta_{\text{tree}}$ at `p = 0.0456 @256 / 0.0243 @full`) were evaluated strictly at **dataset-level paired means** (`N=28` / `N=14`, zero pseudoreplication):

| Track & Subset (`5` seeds × `5` folds) | `MLPPrior` | `TreePrior` | `HybridPrior` | `Tree − MLP` (`p_raw / p_holm`, `ROPE ±0.005`) | `Hybrid − Tree` (`p_raw / p_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`matched_256` Full 28 (AUROC)** | `0.8331` | `0.8299` | **`0.8331`** | `-0.0032` (`0.508 / 1.000`, `8W/8T/12L`) | `+0.0032` (`0.295 / 0.884`) |
| **`matched_256` Regime A (14)** | `0.7921` | **`0.7969`** | `0.7949` | `+0.0049` (`0.542 / 1.000`, `7W/2T/5L`) | `-0.0020` (`0.502 / 1.000`) |
| **`matched_256` Regime B (14)** | **`0.8741`** | `0.8629` | `0.8713` | **`-0.0112`** (**`0.020 / 0.0405`**, `1W/6T/7L`) | **`+0.0084`** (**`0.004 / 0.0121`**) |
| **`full_train` Full 28 (AUROC)** | `0.8398` | `0.8352` | **`0.8404`** | `-0.0045` (`0.227 / 0.454`, `7W/6T/15L`) | `+0.0052` (`0.059 / 0.176`) |
| **`full_train` Regime B (14)** | **`0.8774`** | `0.8659` | `0.8757` | **`-0.0115`** (**`0.0085 / 0.0171`**, `1W/4T/9L`) | **`+0.0097`** (**`0.0023 / 0.0070`**) |
| **`matched_256` 5-Seed Ens AUROC** | `0.8395` | `0.8376` | **`0.8420`** | Wins Reg A (`0.8049`) **and** Reg B (`0.8791`) | Lowest JSD (`0.00865` bits) |
| **`full_train` 5-Seed Ens AUROC** | `0.8460` | `0.8447` | **`0.8488`** | Ties Reg A (`0.8141`) **and** wins Reg B (`0.8835`) | Lowest JSD (`0.00824` bits) |

![28-Dataset OpenML Honest Verdict, 5-Seed JSD, and Target Smoothing](assets/figures/fig5_openml28_honest_verdict.png)

---

### 7. Architecture Blueprint, Reproducible Runtimes & Honest Limitations

![TreePrior-nanoTabPFN Controlled Experiment Blueprint](assets/figures/fig6_nanotabpfn_mechanism_blueprint.png)

#### Reproducible Training Runtimes (`0` TabPFN API Credits)
- **Fast Single-Run Anchor (`1,500` steps, `N=128, F=5`):** `155.4 s` (`2.6 min`) on a single Tesla T4 (`breast_cancer` 5-fold AUROC `0.9934`).
- **Full `2,500`-Step Variable-Shape Run (`B=32, N∈[64,256], F∈[4,20]`):** `9.1–10.4 min` on Tesla T4 (`~30 min` per 5-seed prior on Kaggle `2× T4`; `~62–104 min` on single cloud CPU).
- **Exact Scripts:** [`src/audit_priors.py`](src/audit_priors.py) (500-table audit), [`src/prepare_openml_suite.py`](src/prepare_openml_suite.py) (28-dataset OpenML manifest), [`src/build_stage1a_kernels.py`](src/build_stage1a_kernels.py) (Kaggle GPU pretraining), and [`colab/run_phase1_hybrid_and_eval.py`](colab/run_phase1_hybrid_and_eval.py) (Colab T4 Hybrid + Stage 1B evaluation).

#### Honest Limitations & What Was Falsified
1. **Clean Regime A Macro Lift Was Falsified at `N=14`:** On clean, uncorrupted tree-favored datasets, pure `TreePrior` only nudged ahead (`+0.49 pp, p = 0.54`, L2O `+0.89 pp`), and overall Spearman $\rho(\Delta_{\text{tree}}, L) = +0.132$ (`p = 0.496`) was non-significant. Clean tabular data alone does not justify abandoning smooth priors.
2. **Pure `TreePrior` Calibration & Smooth-Regime Tax:** Oblivious tree tables have higher intrinsic sample complexity (`train loss 0.6325 vs 0.5270`), translating into worse test Log-Loss (`0.4638 vs 0.4479`), higher Adaptive ECE (`0.1252 vs 0.1157`), and a statistically significant `-1.15 pp` AUROC drop on smooth Regime B (`p_holm = 0.0171`).
3. **Capacity Ceiling vs. Frontier TabPFN:** Our controlled `356,066`-parameter `nanoTabPFN` trails tuned classical `LightGBM` (`0.8721` full-train 28-dataset mean vs. `Hybrid` 5-seed ensemble `0.8488`) by design — isolating prior geometry cleanly at small scale rather than chasing SOTA with 100M parameters.
4. **Clean Haar Rotation (`N=13`):** While exact axis-alignment ordering held (`LogReg 0.000 < MLPCls +0.002 < MLPPrior +0.004 < Hybrid +0.006 < TreePrior +0.011 < RF +0.018 < LGBM +0.020`), clean `Tree − MLP` drop alone did not reach significance across 13 datasets (`p = 0.414`); significance emerged decisively once irrelevant noise columns were present (`d = 1.49, p = 0.000732`).

---

### 8. Attribution & Licenses
- **`automl/nanoTabPFN`** (`arXiv:2511.03634`, Apache-2.0 License) — exact `356,066`-parameter backbone architecture (`nanotabpfn_tree/model.py`).
- **`NanoTabICL`** (`rand_tree_func` oblivious decision-tree prior inspiration), **Grinsztajn et al. (2022)** (irregularity, rotation, and uninformative-feature probes), **Hu & Ghelichi (2026)** (Layer 1–3 feature-attention gating metrics), **PriorFuse (2026)** (in-context Bayesian model averaging across mixed priors), and **OpenML-CC18 / TabArena** (28 public binary datasets, fetched strictly at runtime into gitignored `data/openml_cache/`).
- *Built with PriorLabs-TabPFN* · Zero hosted TabPFN API credits consumed (`0` `tabpfn_client` imports).
