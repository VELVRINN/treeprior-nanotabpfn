"""Training & AdamWScheduleFree checkpoint utilities for TreePrior-nanoTabPFN."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from schedulefree import AdamWScheduleFree

from .model import EXACT_NANO_TABPFN_PARAMS, NanoTabPFNModel, count_parameters
from .priors import PriorConfig, PriorDataStream


@dataclass
class TrainConfig:
    prior_type: str = "hybrid_50_50"
    tree_prob: float = 0.5
    steps: int = 100
    batch_size: int = 32
    lr: float = 4e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 50
    grad_clip: float = 1.0
    seed: int = 42
    device: str = "cpu"
    min_features: int = 4
    max_features: int = 20
    min_seq_len: int = 64
    max_seq_len: int = 256


def save_schedulefree_checkpoint(
    model: NanoTabPFNModel,
    optimizer: AdamWScheduleFree,
    path: Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save eval-mode Schedule-Free weights cleanly (switching optimizer.eval() -> save -> optimizer.train())."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    optimizer.eval()
    model.eval()
    payload = {
        "model_config": {
            "embedding_size": model.embedding_size,
            "num_attention_heads": model.num_attention_heads,
            "mlp_hidden_size": model.mlp_hidden_size,
            "num_layers": model.num_layers,
            "num_outputs": model.num_outputs,
        },
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    if was_training:
        model.train()
        optimizer.train()
    return path


def load_checkpoint_model(path: Path, device: str = "cpu") -> Tuple[NanoTabPFNModel, Dict[str, Any]]:
    """Load saved eval-mode NanoTabPFNModel checkpoint."""
    dev = torch.device(device)
    ckpt = torch.load(Path(path), map_location=dev, weights_only=True)
    model = NanoTabPFNModel(**ckpt.get("model_config", {}))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev)
    model.eval()
    return model, ckpt.get("metadata", {})


def train_nanotabpfn(
    cfg: TrainConfig,
    save_path: Optional[Path] = None,
    log_every: int = 25,
) -> Tuple[NanoTabPFNModel, AdamWScheduleFree, Dict[str, Any]]:
    """Train exact 356,066-param NanoTabPFNModel on on-the-fly calibrated prior batches."""
    dev = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)

    model = NanoTabPFNModel().to(dev)
    assert count_parameters(model) == EXACT_NANO_TABPFN_PARAMS

    optimizer = AdamWScheduleFree(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        warmup_steps=min(cfg.warmup_steps, max(1, cfg.steps // 5)),
    )
    criterion = nn.CrossEntropyLoss()

    prior_cfg = PriorConfig(
        prior_type=cfg.prior_type,
        tree_prob=cfg.tree_prob,
        min_features=cfg.min_features,
        max_features=cfg.max_features,
        min_seq_len=cfg.min_seq_len,
        max_seq_len=cfg.max_seq_len,
    )
    # Generate batches deterministically on CPU so CPU vs MPS receive bit-identical training sequences!
    stream = PriorDataStream(prior_cfg, batch_size=cfg.batch_size, seed=cfg.seed + 1000, device="cpu")

    model.train()
    optimizer.train()

    losses: List[float] = []
    step_ms: List[float] = []

    t_start = time.perf_counter()
    for step in range(1, cfg.steps + 1):
        t0 = time.perf_counter()
        batch = stream.next_batch()
        x = batch.x.to(dev)
        y_tr = batch.y[:, : batch.single_eval_pos].to(dev)
        y_te = batch.y[:, batch.single_eval_pos :].long().to(dev)

        optimizer.zero_grad(set_to_none=True)
        logits = model((x, y_tr), single_eval_pos=batch.single_eval_pos)
        loss = criterion(logits.reshape(-1, 2), y_te.reshape(-1))
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        if dev.type == "mps":
            torch.mps.synchronize()
            if step % 4 == 0 or step == cfg.steps:
                torch.mps.empty_cache()
        elif dev.type == "cuda":
            torch.cuda.synchronize()

        dt_ms = (time.perf_counter() - t0) * 1000.0
        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)
        step_ms.append(dt_ms)

        if log_every > 0 and (step == 1 or step % log_every == 0 or step == cfg.steps):
            print(
                f"  [{cfg.device} | {cfg.prior_type} | step {step:4d}/{cfg.steps}] "
                f"loss={loss_val:.4f} ({dt_ms:.1f} ms/step)",
                flush=True,
            )

    total_s = time.perf_counter() - t_start
    # Switch cleanly to eval iterate before saving or returning
    optimizer.eval()
    model.eval()

    # Warm-up excluded median ms/step (skip first 5 JIT/MPS warmup steps when available)
    steady_ms = step_ms[5:] if len(step_ms) > 10 else step_ms
    steady_sorted = sorted(steady_ms)
    median_ms = steady_sorted[len(steady_sorted) // 2]
    mean_ms = sum(steady_ms) / len(steady_ms)

    summary = {
        "train_config": asdict(cfg),
        "n_params": EXACT_NANO_TABPFN_PARAMS,
        "total_s": round(total_s, 3),
        "median_ms_per_step": round(median_ms, 2),
        "mean_ms_per_step": round(mean_ms, 2),
        "loss_first": round(losses[0], 5),
        "loss_last": round(losses[-1], 5),
        "loss_tail10_mean": round(sum(losses[-10:]) / len(losses[-10:]), 5),
        "losses": [round(v, 6) for v in losses],
    }

    if save_path is not None:
        save_schedulefree_checkpoint(model, optimizer, save_path, metadata=summary)

    return model, optimizer, summary
