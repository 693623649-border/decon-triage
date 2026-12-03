import os
import re
import subprocess
import sys
from pathlib import Path

from run_experiment import load_spec, parse_args


def verify_gpu(output):
    for line in output.splitlines():
        name, mib = (item.strip() for item in line.rsplit(",", 1))
        memory = int(mib)
        if (
            "A100" in name
            and re.search(r"\b80GB\b|[-_]80GB", name)
            and memory >= 76 * 1024
            or "RTX PRO 6000" in name
            and memory >= 85 * 1024
        ):
            return name, memory
    raise ValueError("Requires NVIDIA A100 80GB (≥76 GiB) or RTX PRO 6000 (≥85 GiB)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    if args.mode not in ("audit", "pilot_train_val", "full"):
        raise SystemExit("Colab mode must be audit, pilot_train_val, or full")
    entity, project = load_spec().wandb
    for variable, expected in (("WANDB_ENTITY", entity), ("WANDB_PROJECT", project)):
        if os.environ.get(variable, expected) != expected:
            raise SystemExit(f"{variable} must be {expected}")
        os.environ[variable] = expected
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        name, memory = verify_gpu(output)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise SystemExit(f"GPU validation failed: {exc}") from exc
    print(f"GPU verified: {name} ({memory} MiB); W&B {entity}/{project}", flush=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    script = Path(__file__).with_name("run_experiment.py")
    return subprocess.run([sys.executable, str(script), *argv], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
