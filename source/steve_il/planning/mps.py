"""A private CUDA MPS (multi-process service) daemon, so several planner server processes share the GPU concurrently.

Without MPS the GPU time-slices between processes: one cuRobo MPC solve leaves most of the GPU idle, but solves of
different processes never overlap, so 1, 4 or 12 server processes all top out at ~160 control steps/s. With MPS
their kernels run side by side: ~260 /s with 4 processes (``scripts/expert_throughput.py``).

    with MpsDaemon() as mps:
        subprocess.Popen(cmd, env={**env, **mps.client_env})   # clients opt in through two environment variables

Only processes given ``client_env`` use it; the Isaac Sim process does not. The pipe directory is short (under
``~/.cache``) because MPS puts Unix sockets in it (path limit 108 characters). If a run is killed, stop a leftover
daemon with ``CUDA_MPS_PIPE_DIRECTORY=<dir>/pipe nvidia-cuda-mps-control <<< quit``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

_STRIP_PREFIXES = ("CARB", "ISAAC", "OMNI", "EXP_PATH", "KIT", "RESOURCE_NAME", "LD_", "PYTHON")


class MpsDaemon:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else Path.home() / ".cache" / "steve_mps" / str(os.getpid())
        self.client_env = {
            "CUDA_MPS_PIPE_DIRECTORY": str(self.root / "pipe"),
            "CUDA_MPS_LOG_DIRECTORY": str(self.root / "log"),
        }
        if len(self.client_env["CUDA_MPS_PIPE_DIRECTORY"]) > 80:
            raise ValueError(f"MPS pipe directory too long for its Unix sockets: {self.root}")
        self.running = False

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_PREFIXES)}
        return {**env, **self.client_env}

    def start(self) -> MpsDaemon:
        for d in self.client_env.values():
            Path(d).mkdir(parents=True, exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=self._env(), check=True)
        self.running = True
        return self

    def stop(self) -> None:
        if self.running:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=self._env(), timeout=30)
            self.running = False
        shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> MpsDaemon:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
