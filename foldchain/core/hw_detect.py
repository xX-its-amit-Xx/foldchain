"""
Hardware detection: CPU count, RAM, and GPU availability.
Always run this before dispatching GPU-accelerated stages.
"""

from __future__ import annotations

import logging
import multiprocessing
import os

from ..schemas import HardwareInfo

logger = logging.getLogger("foldchain.hw_detect")


def probe() -> HardwareInfo:
    """Return a snapshot of the current machine's hardware resources."""
    cpu_count = multiprocessing.cpu_count()
    total_ram_gb = _ram_gb()
    gpu_available, gpu_count, gpu_names, cuda_version = _probe_gpu()

    info = HardwareInfo(
        cpu_count=cpu_count,
        total_ram_gb=total_ram_gb,
        gpu_available=gpu_available,
        gpu_count=gpu_count,
        gpu_names=gpu_names,
        cuda_version=cuda_version,
    )
    logger.info(
        "Hardware: %d CPU(s), %.1f GB RAM, GPU=%s (%d device(s))",
        cpu_count,
        total_ram_gb,
        "yes" if gpu_available else "no",
        gpu_count,
    )
    return info


def _ram_gb() -> float:
    try:
        import psutil  # optional
        return psutil.virtual_memory().total / (1024**3)
    except ImportError:
        pass
    # Fallback: read /proc/meminfo on Linux
    meminfo = Path("/proc/meminfo") if False else None  # skip on Windows
    try:
        from pathlib import Path
        p = Path("/proc/meminfo")
        if p.exists():
            for line in p.read_text().splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024**2)
    except Exception:
        pass
    return float("nan")


def _probe_gpu() -> tuple[bool, int, list[str], str | None]:
    """
    Try torch first (most reliable), then fall back to nvidia-smi subprocess.
    Returns (available, count, names, cuda_version).
    """
    # --- Attempt 1: torch ---
    try:
        import torch
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(count)]
            cuda_ver = torch.version.cuda
            return True, count, names, cuda_ver
        else:
            return False, 0, [], None
    except ImportError:
        pass

    # --- Attempt 2: nvidia-smi subprocess ---
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            names = [n.strip() for n in result.stdout.strip().splitlines() if n.strip()]
            return bool(names), len(names), names, None
    except Exception:
        pass

    # --- Attempt 3: check environment variable set by CI/container ---
    if os.environ.get("FOLDCHAIN_MOCK_GPU", "").lower() in ("1", "true", "yes"):
        logger.warning("FOLDCHAIN_MOCK_GPU set — simulating 1 GPU for testing.")
        return True, 1, ["Mock GPU (FOLDCHAIN_MOCK_GPU)"], None

    return False, 0, [], None


def require_gpu(stage_name: str) -> None:
    """Raise RuntimeError if no GPU is available for a stage that needs one."""
    info = probe()
    if not info.gpu_available:
        raise RuntimeError(
            f"Stage '{stage_name}' is configured with gpu=true but no GPU was detected. "
            "Set gpu=false to use the CPU backend, or set FOLDCHAIN_MOCK_GPU=1 for testing."
        )
