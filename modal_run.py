"""Run kernel-gym on a Modal GPU.

    modal run modal_run.py                          # A10G: CPU sanity + GPU test + grade
    KG_GPU=H100 modal run modal_run.py --cmd grade  # pick a GPU via env (read at import)
    modal run modal_run.py --cmd test               # just correctness
    modal run modal_run.py --solutions attempts/opus48   # eval-mode: grade attempt dir

Triton has no macOS backend, so the kernels can't run locally; Modal spins up a GPU,
installs torch (which bundles a working Triton on Linux), runs, and tears down.
"""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

GPU = os.environ.get("KG_GPU", "A10G")

REPO = "/root/kernel-gym"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "pytest", "tabulate", "numpy")
    .add_local_dir(
        str(Path(__file__).resolve().parent),
        remote_path=REPO,
        ignore=["**/.venv/**", "**/.git/**", "**/__pycache__/**", "**/*.pyc",
                "**/.pytest_cache/**", "*.json"],
    )
)

app = modal.App("kernel-gym", image=image)


def run_checks(cmd, solutions):
    if cmd not in {"all", "cpu", "test", "grade"}:
        raise ValueError(f"Unknown command: {cmd}")
    sol = ["--solutions", solutions] if solutions else []

    def invoke(*args):
        subprocess.run([sys.executable, "-m", *args], cwd=REPO, check=True)

    if cmd in ("all", "cpu"):
        invoke("pytest", "tests/test_reference_cpu.py", "-q")
    if cmd in ("all", "test"):
        invoke("gym", "test", *sol)
    if cmd in ("all", "grade"):
        with TemporaryDirectory() as folder:
            card = Path(folder) / "card.json"
            invoke("gym", "grade", "--json", str(card), *sol)
            return card.read_text(encoding="utf-8")
    return None


@app.function(gpu=GPU, timeout=2400)
def run(cmd: str = "all", solutions: str = ""):
    import torch
    print(f"torch {torch.__version__} | cuda {torch.cuda.is_available()} | "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    try:
        import triton
        print(f"triton {triton.__version__}", flush=True)
    except Exception as e:
        print(f"triton import failed: {e}", flush=True)

    return run_checks(cmd, solutions)


@app.local_entrypoint()
def main(cmd: str = "all", solutions: str = ""):
    card = run.remote(cmd=cmd, solutions=solutions)
    if card:
        with open("card.json", "w") as f:
            f.write(card)
        print("\nreport card written to ./card.json")
