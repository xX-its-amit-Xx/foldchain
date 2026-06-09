"""
Container execution layer: run a command inside a Docker container.

Falls back to direct subprocess execution when Docker is unavailable and the
tool is installed locally — useful for CI environments that install tools
directly rather than via Docker.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("foldchain.containers")

_DOCKER_CLIENT: Any = None  # lazy-initialised


def _docker_client():
    global _DOCKER_CLIENT
    if _DOCKER_CLIENT is None:
        try:
            import docker
            _DOCKER_CLIENT = docker.from_env()
            _DOCKER_CLIENT.ping()
        except Exception as exc:
            logger.debug("Docker unavailable: %s", exc)
            _DOCKER_CLIENT = False  # sentinel: checked but unavailable
    return _DOCKER_CLIENT if _DOCKER_CLIENT is not False else None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class ContainerRunError(RuntimeError):
    """Raised when a container (or subprocess) exits with a non-zero code."""

    def __init__(self, message: str, returncode: int, logs: str = ""):
        super().__init__(message)
        self.returncode = returncode
        self.logs = logs


def run_in_container(
    image: str,
    command: str | list[str],
    *,
    volumes: Optional[dict[str, dict[str, str]]] = None,
    env: Optional[dict[str, str]] = None,
    work_dir: Optional[str] = None,
    gpu: bool = False,
    timeout: int = 3600,
    fallback_binary: Optional[str] = None,
    fallback_args: Optional[list[str]] = None,
) -> str:
    """
    Run *command* in Docker *image*. Returns combined stdout+stderr as a string.

    Parameters
    ----------
    image:          Docker image name (e.g. 'foldchain/vina:latest').
    command:        Command string or list passed to the container entrypoint.
    volumes:        Docker volume mounts: {host_path: {"bind": container_path, "mode": "rw"}}.
    env:            Extra environment variables.
    work_dir:       Working directory inside the container.
    gpu:            Request NVIDIA GPU device access.
    timeout:        Kill the container after this many seconds.
    fallback_binary: Local binary to call instead when Docker is unavailable.
    fallback_args:  Arguments for the fallback binary call.
    """
    client = _docker_client()

    if client is not None:
        return _run_docker(
            client, image, command,
            volumes=volumes, env=env, work_dir=work_dir,
            gpu=gpu, timeout=timeout,
        )

    # --- Docker unavailable: attempt local fallback ---
    if fallback_binary and shutil.which(fallback_binary):
        logger.warning(
            "Docker unavailable; running '%s' locally as fallback.", fallback_binary
        )
        return _run_subprocess(fallback_binary, fallback_args or [], timeout=timeout, env=env)

    raise ContainerRunError(
        f"Cannot execute tool: Docker is not available and no local fallback found "
        f"(tried: {fallback_binary!r}). "
        "Install Docker or the tool locally.",
        returncode=1,
    )


def image_exists_locally(image: str) -> bool:
    client = _docker_client()
    if client is None:
        return False
    try:
        client.images.get(image)
        return True
    except Exception:
        return False


def pull_image(image: str) -> None:
    client = _docker_client()
    if client is None:
        raise RuntimeError("Docker is not available; cannot pull image.")
    logger.info("Pulling image: %s", image)
    client.images.pull(image)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_docker(
    client,
    image: str,
    command: str | list[str],
    *,
    volumes: Optional[dict[str, dict[str, str]]],
    env: Optional[dict[str, str]],
    work_dir: Optional[str],
    gpu: bool,
    timeout: int,
) -> str:
    device_requests = []
    if gpu:
        try:
            import docker
            device_requests = [docker.types.DeviceRequest(count=-1, capabilities=[["gpu"]])]
            logger.info("Requesting all available GPUs for container run.")
        except Exception:
            logger.warning("Could not configure GPU device requests; running without GPU.")

    kwargs: dict[str, Any] = dict(
        image=image,
        command=command,
        volumes=volumes or {},
        environment=env or {},
        working_dir=work_dir,
        device_requests=device_requests,
        detach=True,
        remove=False,
    )

    container = client.containers.run(**kwargs)
    try:
        result = container.wait(timeout=timeout)
        logs = container.logs().decode(errors="replace")
        exit_code = result.get("StatusCode", 1)
        if exit_code != 0:
            raise ContainerRunError(
                f"Container exited with code {exit_code}. Logs:\n{logs[-2000:]}",
                returncode=exit_code,
                logs=logs,
            )
        return logs
    finally:
        try:
            container.remove(force=True)
        except Exception:
            pass


def _run_subprocess(
    binary: str,
    args: list[str],
    *,
    timeout: int,
    env: Optional[dict[str, str]],
) -> str:
    merged_env = {**os.environ, **(env or {})}
    cmd = [binary] + args
    logger.debug("Subprocess: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=merged_env,
    )
    combined = result.stdout + result.stderr
    if result.returncode != 0:
        raise ContainerRunError(
            f"Subprocess '{binary}' failed (code {result.returncode}). "
            f"Output:\n{combined[-2000:]}",
            returncode=result.returncode,
            logs=combined,
        )
    return combined
