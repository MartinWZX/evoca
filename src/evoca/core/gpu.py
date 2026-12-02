"""Single-GPU exclusive lease manager backed by fcntl file locking."""

from __future__ import annotations

import fcntl
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

from evoca.paths import project_root, safe_join


class GpuLockTimeout(TimeoutError):
    """Raised when the GPU lock cannot be acquired within timeout."""


class GpuLease:
    """Context manager ensuring exclusive access to the single local GPU."""

    def __init__(
        self,
        owner: str = "evoca",
        timeout_seconds: float = 30.0,
        lock_path: Path | str | None = None,
        before_acquire: Callable[[], None] | None = None,
    ) -> None:
        self.owner = owner
        self.timeout_seconds = timeout_seconds
        if lock_path is None:
            self.lock_path = safe_join(project_root(), "runs", "gpu.lock")
        else:
            self.lock_path = safe_join(project_root(), lock_path)
        self.before_acquire = before_acquire
        self._fh: IO[str] | None = None

    def acquire(self) -> GpuLease:
        if self.before_acquire is not None:
            self.before_acquire()
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fh.seek(0)
                fh.truncate()
                fh.write(f"{self.owner}:{os.getpid()}\n")
                fh.flush()
                self._fh = fh
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    fh.close()
                    raise GpuLockTimeout(
                        f"Timed out after {self.timeout_seconds}s waiting for {self.lock_path}"
                    ) from None
                time.sleep(0.1)

    def release(self) -> None:
        if self._fh is not None:
            try:
                self._fh.seek(0)
                self._fh.truncate()
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> GpuLease:
        return self.acquire()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()
