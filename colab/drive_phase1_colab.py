"""Zero-local-compute Colab T4 driver for Door 22 Hybrid pretraining + Stage 1B Eval.

Runs each Hybrid seed synchronously over `colab exec --timeout 0` (so Colab never idle-disconnects),
downloads every finished checkpoint immediately to `weights/all_seeds/` (resume-safe), executes
Stage 1B (28 OpenML datasets + 5 probes), unpacks outputs into `results/eval/` and `weights/`,
and terminates the Colab T4 runtime cleanly in a `finally` block.
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "door22-p1-t4b"
SEEDS = [0, 1, 2, 3, 4]


def _run(cmd: list[str], input_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, input=input_text, text=True, check=check)


def _colab_exec(code: str) -> None:
    _run(["colab", "exec", "-s", SESSION, "--timeout", "0"], input_text=code, check=True)


def main() -> None:
    weights_dir = ROOT / "weights"
    all_seeds_dir = weights_dir / "all_seeds"
    eval_dir = ROOT / "results" / "eval"
    all_seeds_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Package Stage 1A MLP/Tree inputs + any already-completed Hybrid checkpoints for resume
    inputs_tar = Path("/tmp/door22_p1_colab_inputs.tar.gz")
    with tarfile.open(inputs_tar, "w:gz") as tf:
        for py in sorted((ROOT / "nanotabpfn_tree").glob("*.py")):
            tf.add(py, arcname=f"nanotabpfn_tree/{py.name}")
        tf.add(
            ROOT / "results" / "data_manifest" / "openml_28_manifest.json",
            arcname="results/data_manifest/openml_28_manifest.json",
        )
        for name in ("train_summary_mlp_prior.json", "train_summary_tree_prior.json"):
            tf.add(eval_dir / name, arcname=f"results/eval/{name}")
        for pt in sorted(all_seeds_dir.glob("*.pt")):
            tf.add(pt, arcname=f"weights/all_seeds/{pt.name}")
        for js in sorted(eval_dir.glob("hybrid_run_s*.json")):
            tf.add(js, arcname=js.name)

    print(f"Created {inputs_tar} ({inputs_tar.stat().st_size / 1e6:.1f} MB)", flush=True)
    _run(["colab", "new", "-s", SESSION, "--gpu", "T4"])
    try:
        _colab_exec(
            "import os, torch\n"
            "os.makedirs('/content/work/checkpoints', exist_ok=True)\n"
            "print('COLAB READY GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', flush=True)\n"
        )
        _run(["colab", "upload", "-s", SESSION, str(inputs_tar), "/content/work/inputs.tar.gz"])
        _run(
            [
                "colab",
                "upload",
                "-s",
                SESSION,
                str(ROOT / "colab" / "run_phase1_hybrid_and_eval.py"),
                "/content/work/run_phase1_hybrid_and_eval.py",
            ]
        )
        _colab_exec(
            "import shutil, subprocess\n"
            "from pathlib import Path\n"
            "subprocess.check_call(['tar', '-xzf', '/content/work/inputs.tar.gz', '-C', '/content/work'])\n"
            "for p in Path('/content/work/weights/all_seeds').glob('hybrid_50_50_*.pt'):\n"
            "    shutil.copy2(p, Path('/content/work/checkpoints') / p.name)\n"
            "print('Unpacked inputs & installed deps check next.', flush=True)\n"
        )

        # Run each Hybrid seed synchronously with live output and immediate local sync
        for s in SEEDS:
            need_files = (
                [
                    "hybrid_50_50_s0.pt",
                    "hybrid_50_50_s0_step0.pt",
                    "hybrid_50_50_s0_step250.pt",
                    "hybrid_50_50_s0_step1000.pt",
                    "hybrid_50_50_s0_step2500.pt",
                    "hybrid_50_50_s0_step4000.pt",
                ]
                if s == 0
                else [f"hybrid_50_50_s{s}.pt"]
            )
            run_json = eval_dir / f"hybrid_run_s{s}.json"
            if run_json.exists() and all((all_seeds_dir / fn).exists() for fn in need_files):
                print(f"[SKIP] hybrid_50_50 s{s} already synced locally.", flush=True)
                continue

            print(f"=== Running HybridPrior seed {s} on Colab T4 ===", flush=True)
            _colab_exec(
                "import subprocess, sys\n"
                f"subprocess.check_call([sys.executable, '-u', '/content/work/run_phase1_hybrid_and_eval.py', '--mode', 'seed', '--seed', '{s}'])\n"
            )
            for fn in need_files:
                _run(["colab", "download", "-s", SESSION, f"/content/work/checkpoints/{fn}", str(all_seeds_dir / fn)])
            _run(["colab", "download", "-s", SESSION, f"/content/work/hybrid_run_s{s}.json", str(run_json)])
            if s == 0:
                shutil.copy2(all_seeds_dir / "hybrid_50_50_s0.pt", weights_dir / "hybrid_50_50_s0.pt")
            print(f"[SYNCED] hybrid_50_50 s{s} saved locally!", flush=True)

        print("=== Finalizing Hybrid summary & Running Stage 1B (28 OpenML + 5 Probes) ===", flush=True)
        _colab_exec(
            "import subprocess, sys\n"
            "subprocess.check_call([sys.executable, '-u', '/content/work/run_phase1_hybrid_and_eval.py', '--mode', 'finalize_hybrid'])\n"
            "subprocess.check_call([sys.executable, '-u', '/content/work/run_phase1_hybrid_and_eval.py', '--mode', 'stage1b'])\n"
        )

        out_tar = Path("/tmp/door22_phase1_outputs.tar.gz")
        _run(["colab", "download", "-s", SESSION, "/content/work/door22_phase1_outputs.tar.gz", str(out_tar)])
        with tarfile.open(out_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.startswith("checkpoints/"):
                    fname = Path(member.name).name
                    dst = all_seeds_dir / fname
                    with tf.extractfile(member) as src_f:
                        assert src_f is not None
                        dst.write_bytes(src_f.read())
                else:
                    dst = eval_dir / Path(member.name).name
                    with tf.extractfile(member) as src_f:
                        assert src_f is not None
                        dst.write_bytes(src_f.read())
        shutil.copy2(all_seeds_dir / "hybrid_50_50_s0.pt", weights_dir / "hybrid_50_50_s0.pt")
        out_tar.unlink(missing_ok=True)
        print("ALL STAGE 1A + STAGE 1B OUTPUTS DOWNLOADED & UNPACKED LOCALLY!", flush=True)
    finally:
        inputs_tar.unlink(missing_ok=True)
        print(f"Stopping Colab session '{SESSION}'...", flush=True)
        _run(["colab", "stop", "-s", SESSION], check=False)


if __name__ == "__main__":
    main()
