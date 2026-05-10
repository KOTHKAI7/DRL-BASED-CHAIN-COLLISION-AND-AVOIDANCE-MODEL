"""Verify the DRL-CCA runtime surface before training."""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", module="tensorflow")


def _status_line(passed: bool, name: str, message: str) -> str:
    status = "PASS" if passed else "FAIL"
    return f"{status:<4} {name:<28} {message}"


def check_python() -> tuple[bool, str]:
    version = sys.version_info
    if version.major == 3 and version.minor >= 10:
        return True, f"Python {version.major}.{version.minor}.{version.micro}"
    return False, f"Need Python 3.10+ (found {version.major}.{version.minor}.{version.micro})"


def check_linux_runtime() -> tuple[bool, str]:
    system = platform.system()
    if system != "Linux":
        return False, f"train.py requires Linux/WSL; current platform is {system}"
    project_root = Path(__file__).resolve().parents[1].as_posix()
    if project_root.startswith("/mnt/"):
        return False, f"Repo is under /mnt ({project_root}); move it into the WSL filesystem"
    return True, f"Linux runtime OK ({project_root})"


def check_module(module_name: str, label: str | None = None) -> tuple[bool, str]:
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return False, str(exc)
    version = getattr(module, "__version__", "imported")
    return True, f"{label or module_name} {version}"


def check_sionna_rt() -> tuple[bool, str]:
    try:
        spec = importlib.util.find_spec("sionna.rt")
    except Exception as exc:
        return False, str(exc)
    if spec is None:
        return False, "sionna.rt not found"
    return True, "sionna.rt available"


def check_sumo_home() -> tuple[bool, str]:
    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        return False, "SUMO_HOME is not set"
    if not Path(sumo_home).is_dir():
        return False, f"SUMO_HOME does not exist: {sumo_home}"
    return True, sumo_home


def check_sumo_binary() -> tuple[bool, str]:
    try:
        result = subprocess.run(
            ["sumo", "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)
    if result.returncode != 0:
        stderr = result.stderr.strip() or f"exit code {result.returncode}"
        return False, stderr
    first_line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else "sumo available"
    return True, first_line


def check_cuda() -> tuple[bool, str]:
    try:
        import torch
    except Exception as exc:
        return False, str(exc)
    if not torch.cuda.is_available():
        return True, "CUDA not visible; CPU / Rician mode still usable"
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    return True, f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f} GiB VRAM)"


CHECKS = [
    ("Python", check_python),
    ("Linux runtime", check_linux_runtime),
    ("NumPy", lambda: check_module("numpy")),
    ("Pandas", lambda: check_module("pandas")),
    ("PyYAML", lambda: check_module("yaml", label="PyYAML")),
    ("Matplotlib", lambda: check_module("matplotlib")),
    ("PyTorch", lambda: check_module("torch")),
    ("CUDA visibility", check_cuda),
    ("Gymnasium", lambda: check_module("gymnasium")),
    ("TraCI", lambda: check_module("traci")),
    ("sumolib", lambda: check_module("sumolib")),
    ("sionna.rt", check_sionna_rt),
    ("SUMO_HOME", check_sumo_home),
    ("sumo binary", check_sumo_binary),
]


def main() -> int:
    print("=" * 72)
    print("DRL-CCA Runtime Verification")
    print("=" * 72)
    all_passed = True
    for name, fn in CHECKS:
        try:
            passed, message = fn()
        except Exception as exc:  # pragma: no cover - defensive
            passed, message = False, f"unexpected error: {exc}"
        print(_status_line(passed, name, message))
        all_passed = all_passed and passed
    print("=" * 72)
    if all_passed:
        print("Environment looks ready for train.py.")
        return 0
    print("One or more checks failed. Fix them before running train.py inside WSL/Linux.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
