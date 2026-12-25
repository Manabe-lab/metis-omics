"""metis_detach.py — start background workers detached from the app's service.

When the app runs as a systemd service with KillMode=control-group (the default),
restarting the service also kills every worker process started from it. Started
through `systemd-run --user --scope`, a worker sits in its own scope (cgroup) and
keeps running across the restart.

Usage (in a page):
    from metis_detach import detached_prefix
    subprocess.Popen(detached_prefix("celloracle") + [python, worker, job_dir],
                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

systemd-run creates the scope and then execs the given command, so the PID and
process group of the Popen are the same as with a direct launch (liveness checks
by PID and cancel through killpg keep working).
Where systemd-run cannot be used, [] is returned (= plain direct launch).
"""
import os
import re
import shutil
import subprocess
import uuid

_probe = None   # None = not checked yet, [] = unavailable, [...] = common command prefix


def _base_prefix():
    global _probe
    if _probe is not None:
        return _probe
    _probe = []
    sdrun = shutil.which("systemd-run") or (
        "/usr/bin/systemd-run" if os.path.isfile("/usr/bin/systemd-run") else None)
    envbin = "/usr/bin/env"
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    if not sdrun or not os.path.isfile(envbin) or not os.path.isdir(runtime_dir):
        return _probe
    # Set XDG_RUNTIME_DIR explicitly through `env`, so the user manager is reachable
    # even when the env passed to Popen lacks it (env → systemd-run → worker is a
    # chain of execs; the PID stays the same)
    base = [envbin, f"XDG_RUNTIME_DIR={runtime_dir}",
            sdrun, "--user", "--scope", "--quiet", "--collect"]
    try:
        ok = subprocess.run(base + ["true"], env={"PATH": "/usr/bin:/bin"}, timeout=10,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL).returncode == 0
    except Exception:
        ok = False
    if ok:
        _probe = base
    return _probe


def detached_prefix(tag="job"):
    """Return the list to put in front of a worker command ([] where unavailable).
    `tag` goes into the scope name (metis-<tag>-<random>.scope)."""
    base = _base_prefix()
    if not base:
        return []
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(tag)).strip("-") or "job"
    return base + [f"--unit=metis-{safe}-{uuid.uuid4().hex[:8]}"]
