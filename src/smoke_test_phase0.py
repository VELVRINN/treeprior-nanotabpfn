"""100-step local MacBook smoke test: CPU vs MPS loss parity & projected runtimes (Phase 0)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from nanotabpfn_tree.train import TrainConfig, train_nanotabpfn

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "results" / "eval" / "phase0_smoke_test.json"


def run_smoke_test() -> Dict[str, Any]:
    mps_avail = bool(torch.backends.mps.is_available())
    print(f"Running Phase 0 local smoke test (MPS available={mps_avail})...", flush=True)

    # 1) 25-step CPU vs MPS loss-curve parity check (identical prior stream & seed)
    cfg_cpu_25 = TrainConfig(prior_type="hybrid_50_50", steps=25, batch_size=32, seed=123, device="cpu")
    _, _, res_cpu_25 = train_nanotabpfn(cfg_cpu_25, log_every=25)

    parity: Dict[str, Any] = {"mps_available": mps_avail}
    if mps_avail:
        cfg_mps_25 = TrainConfig(prior_type="hybrid_50_50", steps=25, batch_size=32, seed=123, device="mps")
        _, _, res_mps_25 = train_nanotabpfn(cfg_mps_25, log_every=25)
        diffs = np.abs(np.array(res_cpu_25["losses"]) - np.array(res_mps_25["losses"]))
        parity.update(
            {
                "steps": 25,
                "cpu_loss_first": res_cpu_25["loss_first"],
                "mps_loss_first": res_mps_25["loss_first"],
                "cpu_loss_last": res_cpu_25["loss_last"],
                "mps_loss_last": res_mps_25["loss_last"],
                "max_abs_loss_diff": round(float(diffs.max()), 6),
                "mean_abs_loss_diff": round(float(diffs.mean()), 6),
                "cpu_median_ms_per_step": res_cpu_25["median_ms_per_step"],
                "mps_median_ms_per_step": res_mps_25["median_ms_per_step"],
            }
        )

    # 2) Full 100-step timing benchmark on CPU and MPS (batch_size=32, N in [64, 256], F in [4, 20])
    print("Running 100-step timing on CPU...", flush=True)
    cfg_cpu_100 = TrainConfig(prior_type="hybrid_50_50", steps=100, batch_size=32, seed=42, device="cpu")
    _, _, res_cpu_100 = train_nanotabpfn(cfg_cpu_100, log_every=25)

    def _project(ms_per_step: float) -> Dict[str, float]:
        return {
            "ms_per_step": round(ms_per_step, 2),
            "fast_laptop_1500_steps_min": round((ms_per_step * 1500.0) / 60000.0, 2),
            "full_2500_steps_min": round((ms_per_step * 2500.0) / 60000.0, 2),
        }

    timing: Dict[str, Any] = {
        "cpu_100": {
            "total_s": res_cpu_100["total_s"],
            "loss_first": res_cpu_100["loss_first"],
            "loss_tail10_mean": res_cpu_100["loss_tail10_mean"],
            "median_projection": _project(res_cpu_100["median_ms_per_step"]),
            "mean_projection": _project(res_cpu_100["mean_ms_per_step"]),
        }
    }

    if mps_avail:
        print("Running 100-step timing on MPS...", flush=True)
        cfg_mps_100 = TrainConfig(prior_type="hybrid_50_50", steps=100, batch_size=32, seed=42, device="mps")
        _, _, res_mps_100 = train_nanotabpfn(cfg_mps_100, log_every=25)
        timing["mps_100"] = {
            "total_s": res_mps_100["total_s"],
            "loss_first": res_mps_100["loss_first"],
            "loss_tail10_mean": res_mps_100["loss_tail10_mean"],
            "median_projection": _project(res_mps_100["median_ms_per_step"]),
            "mean_projection": _project(res_mps_100["mean_ms_per_step"]),
        }

    payload = {
        "torch_version": torch.__version__,
        "parity_25_steps": parity,
        "timing_100_steps": timing,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved Phase 0 smoke test -> {OUT_PATH}", flush=True)
    return payload


if __name__ == "__main__":
    out = run_smoke_test()
    print(json.dumps(out, indent=2))
