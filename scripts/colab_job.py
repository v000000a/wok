"""Launch a long-running job on the Colab VM in the background (detached)."""
from __future__ import annotations

import os
import subprocess
import sys

sys.path.insert(0, "/content")

JOB_DIR = "/content/jobs"
os.makedirs(JOB_DIR, exist_ok=True)


def launch(name: str, cmd: list[str], log: str | None = None) -> None:
    log = log or os.path.join(JOB_DIR, f"{name}.log")
    pidfile = os.path.join(JOB_DIR, f"{name}.pid")
    if os.path.isfile(pidfile):
        old = open(pidfile).read().strip()
        try:
            os.kill(int(old), 0)
            print(f"[job] '{name}' already running (pid {old}); not launching again")
            return
        except ProcessLookupError:
            pass
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="true")
    f = open(log, "ab")
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True, cwd="/content")
    with open(pidfile, "w") as pf:
        pf.write(str(p.pid))
    print(f"[job] launched '{name}' pid={p.pid} log={log}")


if __name__ == "__main__":
    # Usage from colab exec:
    #   from scripts.colab_job import launch; launch("prep", [sys.executable, "-m", "scripts.prepare_data", ...])
    raise SystemExit("Import launch() and call it from a Colab exec cell.")
