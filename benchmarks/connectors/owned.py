"""Linux supervisor for a connector invocation and all of its descendants."""

from __future__ import annotations

import ctypes
import os
import signal

# Only the scheduler's connector CLI argv is forwarded to the supervised process.
import subprocess  # nosec B404
import sys
import time
from contextlib import suppress

import psutil

PR_SET_CHILD_SUBREAPER = 36
POLL_SECONDS = 0.05


def enable_subreaper() -> None:
    if sys.platform != "linux":
        raise RuntimeError("connector process supervision requires Linux")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno))


def remaining(owner: psutil.Process, root: subprocess.Popen) -> list[psutil.Process]:
    root.poll()
    children = owner.children(recursive=True)
    for child in children:
        if child.pid != root.pid:
            # Only direct children, including adopted orphans, can be reaped here.
            with suppress(ChildProcessError):
                os.waitpid(child.pid, os.WNOHANG)
    return [child for child in children if child.is_running()]


def has_children() -> bool:
    # A /proc scan can race reparenting. The kernel's child list is definitive.
    try:
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except ChildProcessError:
        return False
    return True


def drain(
    owner: psutil.Process, root: subprocess.Popen, sig: int, seconds: float
) -> None:
    deadline = time.monotonic() + seconds
    signalled = set()
    while time.monotonic() < deadline:
        children = remaining(owner, root)
        if not children and not has_children():
            return
        for child in set(children) - signalled:
            # psutil checks process identity before signalling, including PID reuse.
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied as error:
                print(
                    f"connector cleanup could not signal {child.pid}: {error}",
                    file=sys.stderr,
                )
            signalled.add(child)
        time.sleep(POLL_SECONDS)


def clean(owner: psutil.Process, root: subprocess.Popen) -> bool:
    # Leave time to report residuals before the suite's ten-second stop deadline.
    drain(owner, root, signal.SIGTERM, 4)
    drain(owner, root, signal.SIGKILL, 3)
    children = remaining(owner, root)
    if has_children():
        pids = [child.pid for child in children]
        print(
            f"connector cleanup incomplete; remaining owned PIDs: {pids}",
            file=sys.stderr,
        )
        return False
    return True


def supervise(argv: list[str]) -> int:
    enable_subreaper()
    cancelled = None

    def cancel(signum, _frame):
        nonlocal cancelled
        cancelled = signum

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    owner = psutil.Process()
    # This wrapper receives argv only from the connector scheduler.
    # nosemgrep: dangerous-subprocess-use-audit, python_exec_rule-subprocess-call
    root = subprocess.Popen(argv)  # nosec B603
    while cancelled is None and root.poll() is None:
        time.sleep(POLL_SECONDS)
    return finish(owner, root, cancelled)


def finish(owner: psutil.Process, root: subprocess.Popen, cancelled: int | None) -> int:
    children = remaining(owner, root)
    if cancelled is not None or has_children():
        print(
            f"connector {'cancelled' if cancelled is not None else 'left descendants'};"
            f" cleaning owned PIDs: {[p.pid for p in children]}",
            file=sys.stderr,
        )
        if not clean(owner, root):
            return 125
        print("connector cleanup complete", file=sys.stderr)
        return 128 + cancelled if cancelled is not None else 1
    code = root.returncode
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    raise SystemExit(supervise(sys.argv[1:]))
