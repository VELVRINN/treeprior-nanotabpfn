"""Generate the 3 Stage 1A Kaggle Cloud GPU pretraining kernels (15 checkpoints + diagnostics).

Creates:
  1. kaggle_kernels/p1_train_mlp/     -> avioon/door22-p1-train-mlp
  2. kaggle_kernels/p1_train_tree/    -> avioon/door22-p1-train-tree
  3. kaggle_kernels/p1_train_hybrid/  -> avioon/door22-p1-train-hybrid

Each kernel bundles the exact verified `nanotabpfn_tree` package inline (zero drift),
enforces strict Schedule-Free eval/train hygiene, uses exact locked hyperparameters
(356,066 params, fp32, AdamWScheduleFree lr=4e-3 wd=0.0 warmup=250, clip=1.0,
batch_size=32, 2,500 steps, bit-identical covariate stream per seed across priors),
parallelizes across 2 GPUs if `torch.cuda.device_count() >= 2`, and writes all checkpoints
+ training summaries to `/kaggle/working/`.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KERNEL_SPECS = [
    {
        "dir_name": "p1_train_mlp",
        "slug": "door22-p1-train-mlp",
        "prior_type": "mlp_scm",
        "short_name": "mlp_prior",
        "run_breast_cancer_anchor": True,
        "run_hybrid_4000": False,
    },
    {
        "dir_name": "p1_train_tree",
        "slug": "door22-p1-train-tree",
        "prior_type": "tree_scm",
        "short_name": "tree_prior",
        "run_breast_cancer_anchor": False,
        "run_hybrid_4000": False,
    },
    {
        "dir_name": "p1_train_hybrid",
        "slug": "door22-p1-train-hybrid",
        "prior_type": "hybrid_50_50",
        "short_name": "hybrid_50_50",
        "run_breast_cancer_anchor": False,
        "run_hybrid_4000": True,
    },
]


def _build_kernel_script(spec: dict, pkg_b64: dict[str, str]) -> str:
    pkg_json = json.dumps(pkg_b64, indent=2)
    prior_type = spec["prior_type"]
    short_name = spec["short_name"]
    run_bc = spec["run_breast_cancer_anchor"]
    run_h4k = spec["run_hybrid_4000"]

    return f'''"""Stage 1A Kaggle Cloud GPU Pretraining: {prior_type} (5 seeds x 2,500 steps, 0 TabPFN API tokens)."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "schedulefree"])

PKG = {pkg_json}
WORK_DIR = Path("/kaggle/working")
PKG_DIR = WORK_DIR / "nanotabpfn_tree"
PKG_DIR.mkdir(parents=True, exist_ok=True)
for fname, b64 in PKG.items():
    (PKG_DIR / fname).write_bytes(base64.b64decode(b64))
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

PRIOR_TYPE = {prior_type!r}
SHORT_NAME = {short_name!r}
RUN_BC_ANCHOR = {run_bc!r}
RUN_HYBRID_4000 = {run_h4k!r}
SEEDS = [0, 1, 2, 3, 4]


def _train_single_seed(
    seed: int,
    gpu_id: int,
    total_steps: int = 2500,
    save_snapshots: bool = False,
    save_step4000: bool = False,
) -> dict:
    import numpy as np
    import torch
    import torch.nn as nn
    from schedulefree import AdamWScheduleFree

    from nanotabpfn_tree.model import EXACT_NANO_TABPFN_PARAMS, NanoTabPFNModel, count_parameters
    from nanotabpfn_tree.priors import PriorConfig, PriorDataStream
    from nanotabpfn_tree.train import save_schedulefree_checkpoint

    if str(WORK_DIR) not in sys.path:
        sys.path.insert(0, str(WORK_DIR))

    device = torch.device(f"cuda:{{gpu_id}}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = NanoTabPFNModel().to(device)
    assert count_parameters(model) == EXACT_NANO_TABPFN_PARAMS

    optimizer = AdamWScheduleFree(
        model.parameters(),
        lr=4e-3,
        weight_decay=0.0,
        warmup_steps=250,
    )
    criterion = nn.CrossEntropyLoss()

    prior_cfg = PriorConfig(
        prior_type=PRIOR_TYPE,
        tree_prob=0.5,
        min_features=4,
        max_features=20,
        min_seq_len=64,
        max_seq_len=256,
        min_eval_frac=0.15,
        max_eval_frac=0.85,
        calibrate=True,
    )
    # Split-RNG CPU generator guarantees exact bit-identical covariates p(X) across all 3 priors per seed!
    stream = PriorDataStream(prior_cfg, batch_size=32, seed=seed + 1000, device="cpu")

    ckpt_dir = WORK_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save step-0 random initialization snapshot for Seed 0 animation
    if save_snapshots:
        save_schedulefree_checkpoint(
            model,
            optimizer,
            ckpt_dir / f"{{SHORT_NAME}}_s{{seed}}_step0.pt",
            metadata={{"prior_type": PRIOR_TYPE, "seed": seed, "step": 0}},
        )

    model.train()
    optimizer.train()

    run_steps = 4000 if save_step4000 else total_steps
    snapshot_steps = {{250, 1000}} if save_snapshots else set()
    losses = []
    curve_50 = []
    skipped_nonfinite = 0
    wall_at_2500 = None

    t0 = time.perf_counter()
    for step in range(1, run_steps + 1):
        batch = stream.next_batch()
        x = batch.x.to(device, non_blocking=True)
        y_tr = batch.y[:, : batch.single_eval_pos].to(device, non_blocking=True)
        y_te = batch.y[:, batch.single_eval_pos :].long().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model((x, y_tr), single_eval_pos=batch.single_eval_pos)
        loss = criterion(logits.reshape(-1, 2), y_te.reshape(-1))
        if not torch.isfinite(loss):
            skipped_nonfinite += 1
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)

        if step % 50 == 0 or step == 1:
            curve_50.append({{"step": step, "loss": round(loss_val, 5), "loss_ma50": round(float(np.mean(losses[-50:])), 5)}})
        if step in (1, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000):
            elapsed = time.perf_counter() - t0
            print(
                f"  [{{SHORT_NAME}} s{{seed}} gpu{{gpu_id}} | step {{step:4d}}/{{run_steps}}] "
                f"loss={{loss_val:.4f}} ma50={{float(np.mean(losses[-50:])):.4f}} elapsed={{elapsed:.1f}}s",
                flush=True,
            )

        if step in snapshot_steps:
            save_schedulefree_checkpoint(
                model,
                optimizer,
                ckpt_dir / f"{{SHORT_NAME}}_s{{seed}}_step{{step}}.pt",
                metadata={{"prior_type": PRIOR_TYPE, "seed": seed, "step": step, "loss_ma50": round(float(np.mean(losses[-50:])), 5)}},
            )
            # save_schedulefree_checkpoint restores model.train() & optimizer.train(), verify explicitly:
            model.train()
            optimizer.train()

        if step == 2500:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            wall_at_2500 = time.perf_counter() - t0
            meta_2500 = {{
                "prior_type": PRIOR_TYPE,
                "short_name": SHORT_NAME,
                "seed": seed,
                "step": 2500,
                "n_params": EXACT_NANO_TABPFN_PARAMS,
                "wall_s": round(wall_at_2500, 2),
                "loss_ma100": round(float(np.mean(losses[-100:])), 5),
                "skipped_nonfinite": skipped_nonfinite,
            }}
            # Canonical filename + step2500 alias for seed 0
            save_schedulefree_checkpoint(model, optimizer, ckpt_dir / f"{{SHORT_NAME}}_s{{seed}}.pt", metadata=meta_2500)
            if save_snapshots:
                save_schedulefree_checkpoint(model, optimizer, ckpt_dir / f"{{SHORT_NAME}}_s{{seed}}_step2500.pt", metadata=meta_2500)
            if save_step4000:
                model.train()
                optimizer.train()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_wall = time.perf_counter() - t0

    if save_step4000:
        meta_4000 = {{
            "prior_type": PRIOR_TYPE,
            "short_name": SHORT_NAME,
            "seed": seed,
            "step": 4000,
            "n_params": EXACT_NANO_TABPFN_PARAMS,
            "wall_s": round(total_wall, 2),
            "loss_ma100": round(float(np.mean(losses[-100:])), 5),
            "skipped_nonfinite": skipped_nonfinite,
        }}
        save_schedulefree_checkpoint(
            model,
            optimizer,
            ckpt_dir / f"{{SHORT_NAME}}_s{{seed}}_step4000.pt",
            metadata=meta_4000,
        )

    return {{
        "prior_type": PRIOR_TYPE,
        "short_name": SHORT_NAME,
        "seed": seed,
        "gpu_id": gpu_id,
        "steps_main": 2500,
        "steps_total": run_steps,
        "wall_s_2500": round(wall_at_2500 if wall_at_2500 is not None else total_wall, 2),
        "wall_s_total": round(total_wall, 2),
        "ms_per_step_2500": round(((wall_at_2500 or total_wall) * 1000.0) / 2500.0, 2),
        "loss_first": round(losses[0], 5),
        "loss_2500_ma100": round(float(np.mean(losses[2400:2500])), 5) if len(losses) >= 2500 else round(float(np.mean(losses[-100:])), 5),
        "loss_final_ma100": round(float(np.mean(losses[-100:])), 5),
        "skipped_nonfinite": skipped_nonfinite,
        "curve_50": curve_50,
    }}


def _run_fast_laptop_breast_cancer_anchor(gpu_id: int = 0) -> dict:
    """Fast 1,500-step N=128 F=5 sanity check on sklearn breast_cancer (arXiv:2511.03634 ~0.9584 reference)."""
    import numpy as np
    import torch
    import torch.nn as nn
    from schedulefree import AdamWScheduleFree
    from sklearn.datasets import load_breast_cancer
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    from nanotabpfn_tree.model import NanoTabPFNClassifier, NanoTabPFNModel
    from nanotabpfn_tree.priors import PriorConfig, PriorDataStream
    from nanotabpfn_tree.train import save_schedulefree_checkpoint

    device = torch.device(f"cuda:{{gpu_id}}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    model = NanoTabPFNModel().to(device)
    optimizer = AdamWScheduleFree(model.parameters(), lr=4e-3, weight_decay=0.0, warmup_steps=150)
    criterion = nn.CrossEntropyLoss()

    # Train FAST_LAPTOP_MODE (1,500 steps, N=128, F=5) matching arXiv:2511.03634 quickstart
    prior_cfg = PriorConfig(
        prior_type="mlp_scm",
        min_features=5,
        max_features=5,
        min_seq_len=128,
        max_seq_len=128,
        min_eval_frac=0.5,
        max_eval_frac=0.75,
        calibrate=True,
    )
    stream = PriorDataStream(prior_cfg, batch_size=32, seed=555, device="cpu")
    model.train()
    optimizer.train()
    t0 = time.perf_counter()
    losses = []
    for step in range(1, 1501):
        b = stream.next_batch(seq_len=128, num_features=5)
        x = b.x.to(device, non_blocking=True)
        y_tr = b.y[:, : b.single_eval_pos].to(device, non_blocking=True)
        y_te = b.y[:, b.single_eval_pos :].long().to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model((x, y_tr), b.single_eval_pos).reshape(-1, 2), y_te.reshape(-1))
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0

    # Strict eval switch before evaluating & saving
    optimizer.eval()
    model.eval()
    save_schedulefree_checkpoint(
        model,
        optimizer,
        WORK_DIR / "checkpoints" / "mlp_fast_laptop_1500_s0.pt",
        metadata={{"tag": "fast_laptop_1500_n128_f5", "wall_s": round(wall_s, 2)}},
    )

    # Evaluate on sklearn breast_cancer (5-fold CV, plus 50/50 split) using BOTH fast-1500 and main mlp_prior_s0
    X_bc, y_bc = load_breast_cancer(return_X_y=True)
    X_bc = X_bc.astype(np.float32)

    def _eval_bc(m: NanoTabPFNModel) -> dict:
        clf = NanoTabPFNClassifier(model=m, device=device)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_aucs = []
        for tr, te in skf.split(X_bc, y_bc):
            clf.fit(X_bc[tr], y_bc[tr])
            p = clf.predict_proba(X_bc[te])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_bc[te], p)))
        return {{
            "auroc_5fold_mean": round(float(np.mean(fold_aucs)), 4),
            "auroc_5fold_std": round(float(np.std(fold_aucs)), 4),
        }}

    res_fast = _eval_bc(model)

    # Also evaluate main 2,500-step mlp_prior_s0 on breast_cancer
    ckpt_main = torch.load(WORK_DIR / "checkpoints" / "mlp_prior_s0.pt", map_location=device, weights_only=True)
    m_main = NanoTabPFNModel(**ckpt_main["model_config"]).to(device)
    m_main.load_state_dict(ckpt_main["model_state_dict"])
    m_main.eval()
    res_main = _eval_bc(m_main)

    return {{
        "fast_laptop_1500_n128_f5": {{
            "wall_s": round(wall_s, 2),
            "loss_ma100": round(float(np.mean(losses[-100:])), 5),
            "breast_cancer_5fold": res_fast,
        }},
        "main_mlp_prior_s0_2500": {{
            "breast_cancer_5fold": res_main,
        }},
        "arxiv_2511_03634_reference_auroc": 0.9584,
    }}


def main() -> None:
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"=== Stage 1A Training: {{PRIOR_TYPE}} | GPUs={{n_gpus}} {{gpu_names}} ===", flush=True)

    t_all = time.perf_counter()
    runs = []
    if n_gpus >= 2:
        # Run 2 parallel workers across cuda:0 and cuda:1
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
            futs = {{}}
            for idx, s in enumerate(SEEDS):
                gid = idx % 2
                futs[ex.submit(_train_single_seed, s, gid, 2500, s == 0, (s == 0 and RUN_HYBRID_4000))] = s
            for fut in as_completed(futs):
                runs.append(fut.result())
    else:
        for s in SEEDS:
            runs.append(_train_single_seed(s, 0, 2500, s == 0, (s == 0 and RUN_HYBRID_4000)))

    runs.sort(key=lambda r: r["seed"])
    anchor = _run_fast_laptop_breast_cancer_anchor(0) if RUN_BC_ANCHOR else None

    summary = {{
        "prior_type": PRIOR_TYPE,
        "short_name": SHORT_NAME,
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "runs": runs,
        "breast_cancer_anchor": anchor,
    }}
    out_json = WORK_DIR / f"train_summary_{{SHORT_NAME}}.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\\n")
    print(f"DONE {{PRIOR_TYPE}} in {{summary['total_wall_s']:.1f}}s -> {{out_json}}", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    pkg_b64 = {}
    for name in ("__init__.py", "model.py", "priors.py", "train.py"):
        pkg_b64[name] = base64.b64encode((ROOT / "nanotabpfn_tree" / name).read_bytes()).decode("ascii")

    for spec in KERNEL_SPECS:
        kdir = ROOT / "kaggle_kernels" / spec["dir_name"]
        kdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": f"avioon/{spec['slug']}",
            "title": spec["slug"],
            "code_file": f"run_{spec['dir_name']}.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        (kdir / f"run_{spec['dir_name']}.py").write_text(_build_kernel_script(spec, pkg_b64))
        print(f"Built {kdir}")


if __name__ == "__main__":
    main()
