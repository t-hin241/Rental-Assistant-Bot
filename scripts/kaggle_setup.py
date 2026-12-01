"""Prepare a Kaggle GPU session for a training job (Stage 1, step 4).

Run it inside the notebook kernel so the environment variables it sets stay
visible to later `!python -m training...` cells:

    %run /tmp/repo/scripts/kaggle_setup.py --job nlu

Steps, in order: internet check, install pinned deps, paths, secrets, GPU check
per job, time budget (`TRAIN_DEADLINE_TS`), seeds, `outputs/env_report.json`.
Secrets are read from Kaggle Secrets (or the environment locally) and are never
printed. Locally, `--allow-cpu --skip-install` gives a dry run without a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KAGGLE_WORKING = Path("/kaggle/working")
# Outside /kaggle/working, so the model cache does not count toward the output quota.
HF_CACHE = Path("/tmp/hf_cache")  # noqa: S108 - Kaggle scratch disk, single-user VM
SESSION_LIMIT_HOURS = 12
DEFAULT_BUDGET_HOURS = 11  # 12h session minus 1h margin
MIN_FREE_OUTPUT_GB = 5
T4_CAPABILITY = (7, 5)

# Minimum compute capability per job. P100 is 6.0, T4 is 7.5.
JOB_MIN_CAPABILITY: dict[str, tuple[int, int]] = {
    "nlu": (6, 0),
    "smoke": (6, 0),
    "llm": T4_CAPABILITY,  # bitsandbytes 4-bit and recent PyTorch: no Pascal
    "paraphrase": T4_CAPABILITY,
}
REQUIRED_SECRETS = ("HF_TOKEN",)
OPTIONAL_SECRETS = ("WANDB_API_KEY",)
REPORTED_PACKAGES = (
    "torch",
    "transformers",
    "peft",
    "trl",
    "bitsandbytes",
    "accelerate",
    "datasets",
    "seqeval",
    "optimum",
    "huggingface_hub",
    "numpy",
)


class SetupError(RuntimeError):
    """Setup cannot continue; the message tells the user what to change."""


@dataclass
class GpuInfo:
    index: int
    name: str
    total_memory_gb: float
    capability: tuple[int, int]


@dataclass
class SetupResult:
    job: str
    outputs_dir: str
    deadline_ts: float
    precision: str
    seed: int
    gpus: list[GpuInfo] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def log(message: str) -> None:
    print(f"[kaggle_setup] {message}", flush=True)


# 1. Internet -------------------------------------------------------------------


def check_internet(hosts: tuple[str, ...] = ("pypi.org", "huggingface.co"), timeout=5.0) -> None:
    for host in hosts:
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                pass
        except OSError as exc:
            raise SetupError(
                f"Không kết nối được {host}: Internet của notebook đang tắt. "
                "Bật trong Notebook → Settings → Internet → On (tài khoản Kaggle cần "
                "xác minh số điện thoại), rồi chạy lại cell."
            ) from exc
    log("internet: ok")


# 2. Dependencies -----------------------------------------------------------------


def install_requirements(requirements: Path) -> None:
    if not requirements.is_file():
        raise SetupError(f"không thấy {requirements}")
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "-r", str(requirements)]
    log(f"pip install -r {requirements.relative_to(REPO_ROOT)}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-20:])
        raise SetupError(f"pip install thất bại (exit {proc.returncode}):\n{tail}")


# 3. Paths ----------------------------------------------------------------------


def default_outputs_dir() -> Path:
    base = KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else REPO_ROOT
    return base / "outputs"


def configure_paths(outputs_dir: Path, warnings: list[str]) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(HF_CACHE)
    os.environ["HF_DATASETS_CACHE"] = str(HF_CACHE / "datasets")
    os.environ["OUTPUTS_DIR"] = str(outputs_dir)
    free_gb = shutil.disk_usage(outputs_dir).free / 1024**3
    log(f"outputs: {outputs_dir} ({free_gb:.1f} GB trống), HF cache: {HF_CACHE}")
    if free_gb < MIN_FREE_OUTPUT_GB:
        warnings.append(
            f"Chỉ còn {free_gb:.1f} GB trống ở {outputs_dir} (< {MIN_FREE_OUTPUT_GB} GB): "
            "chỉ giữ checkpoint cuối, đẩy phần còn lại lên HF Hub."
        )


# 4. Secrets --------------------------------------------------------------------


def _kaggle_secret(name: str) -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient  # only exists on Kaggle
    except ImportError:
        return None
    try:
        return UserSecretsClient().get_secret(name) or None
    except Exception:  # noqa: BLE001 - Kaggle raises a generic error for a missing secret
        return None


def load_secrets(*, verify_hub: bool) -> list[str]:
    """Export secrets to the environment. Returns the names found, never values."""
    found: list[str] = []
    for name in REQUIRED_SECRETS + OPTIONAL_SECRETS:
        value = os.environ.get(name) or _kaggle_secret(name)
        if value:
            os.environ[name] = value
            found.append(name)
        elif name in REQUIRED_SECRETS:
            raise SetupError(
                f"Thiếu secret {name}. Thêm trong Notebook → Add-ons → Secrets "
                f"(tên đúng là {name}) và bật cho notebook này."
            )
    if verify_hub:
        try:
            from huggingface_hub import HfApi

            HfApi(token=os.environ["HF_TOKEN"]).whoami()
        except Exception as exc:  # noqa: BLE001 - re-raised with context, value not shown
            raise SetupError(
                "HF_TOKEN không hợp lệ hoặc không có quyền (cần quyền write)."
            ) from exc
    log(f"secrets: {', '.join(found)} (giá trị không được in)")
    return found


# 5. GPU ------------------------------------------------------------------------


def detect_gpus() -> list[GpuInfo]:
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    gpus = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        gpus.append(
            GpuInfo(
                i, props.name, round(props.total_memory / 1024**3, 1), (props.major, props.minor)
            )
        )
    return gpus


def check_gpus(job: str, gpus: list[GpuInfo], *, allow_cpu: bool) -> None:
    if not gpus:
        if allow_cpu:
            log("GPU: không có (cho phép vì --allow-cpu, chỉ để debug)")
            return
        raise SetupError(
            "Không có GPU. Bật Notebook → Settings → Accelerator → GPU T4 x2 "
            "(job nlu chạy được cả P100)."
        )
    need = JOB_MIN_CAPABILITY[job]
    weak = [g for g in gpus if g.capability < need]
    if weak:
        names = ", ".join(f"{g.name} (cc {g.capability[0]}.{g.capability[1]})" for g in weak)
        raise SetupError(
            f"Job '{job}' cần GPU compute capability ≥ {need[0]}.{need[1]} nhưng nhận {names}. "
            "Đổi Notebook → Settings → Accelerator sang 'GPU T4 x2' rồi chạy lại."
        )
    for g in gpus:
        cc = f"{g.capability[0]}.{g.capability[1]}"
        log(f"GPU {g.index}: {g.name}, {g.total_memory_gb} GB, cc {cc}")


# 6-7. Budget and seeds -----------------------------------------------------------


def set_deadline(budget_hours: float, start: float) -> float:
    if not 0 < budget_hours < SESSION_LIMIT_HOURS:
        raise SetupError(f"--budget-hours phải trong (0, {SESSION_LIMIT_HOURS})")
    deadline = start + budget_hours * 3600
    os.environ["TRAIN_DEADLINE_TS"] = str(int(deadline))
    log(f"TRAIN_DEADLINE_TS = {datetime.fromtimestamp(deadline, UTC).isoformat()}")
    return deadline


def set_seeds(seed: int) -> None:
    os.environ["TRAIN_SEED"] = str(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# 8. Report ---------------------------------------------------------------------


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in REPORTED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _git_commit() -> str | None:
    git = shutil.which("git")
    if git is None:
        return None
    proc = subprocess.run(  # noqa: S603
        [git, "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or None


def write_env_report(result: SetupResult, started_at: float) -> Path:
    cuda = cudnn = None
    try:
        import torch

        cuda = torch.version.cuda
        cudnn = torch.backends.cudnn.version() if torch.cuda.is_available() else None
    except ImportError:
        pass
    report = {
        "job": result.job,
        "started_at": datetime.fromtimestamp(started_at, UTC).isoformat(),
        "deadline": datetime.fromtimestamp(result.deadline_ts, UTC).isoformat(),
        "precision": result.precision,
        "seed": result.seed,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda": cuda,
        "cudnn": cudnn,
        "gpus": [asdict(g) for g in result.gpus],
        "packages": _package_versions(),
        "git_commit": _git_commit(),
        "kaggle": KAGGLE_WORKING.is_dir(),
        "warnings": result.warnings,
    }
    path = Path(result.outputs_dir) / "env_report.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Non-secret variables, for scripts started outside this kernel.
    run_env = {
        k: os.environ[k]
        for k in ("TRAIN_DEADLINE_TS", "TRAIN_SEED", "TRAIN_PRECISION", "TRAIN_JOB", "HF_HOME")
        if k in os.environ
    }
    (Path(result.outputs_dir) / "run_env.json").write_text(json.dumps(run_env), encoding="utf-8")
    log(f"env report: {path}")
    return path


# Entry point -------------------------------------------------------------------


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--job", required=True, choices=sorted(JOB_MIN_CAPABILITY))
    p.add_argument("--outputs-dir", type=Path, default=None)
    p.add_argument(
        "--requirements", type=Path, default=REPO_ROOT / "requirements" / "train-gpu.txt"
    )
    p.add_argument("--budget-hours", type=float, default=DEFAULT_BUDGET_HOURS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-install", action="store_true", help="dùng thư viện đang có")
    p.add_argument("--skip-internet-check", action="store_true")
    p.add_argument("--allow-cpu", action="store_true", help="debug local, không cần GPU")
    p.add_argument(
        "--no-verify-hub", action="store_true", help="không gọi whoami để kiểm tra token"
    )
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> SetupResult:
    started_at = time.time()
    warnings: list[str] = []
    os.environ["TRAIN_JOB"] = args.job
    os.environ["TRAIN_PRECISION"] = "fp16"  # Kaggle GPUs have no bf16

    if not args.skip_internet_check:
        check_internet()
    if not args.skip_install:
        install_requirements(args.requirements)
    outputs_dir = args.outputs_dir or default_outputs_dir()
    configure_paths(outputs_dir, warnings)
    load_secrets(verify_hub=not args.no_verify_hub)
    gpus = detect_gpus()
    check_gpus(args.job, gpus, allow_cpu=args.allow_cpu)
    deadline = set_deadline(args.budget_hours, started_at)
    set_seeds(args.seed)

    result = SetupResult(
        job=args.job,
        outputs_dir=str(outputs_dir),
        deadline_ts=deadline,
        precision="fp16",
        seed=args.seed,
        gpus=gpus,
        warnings=warnings,
    )
    write_env_report(result, started_at)
    for w in warnings:
        log(f"CẢNH BÁO: {w}")
    log("xong")
    return result


def main(argv: list[str] | None = None) -> SetupResult:
    try:
        return run(parse_args(argv))
    except SetupError as exc:
        log(f"LỖI: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
