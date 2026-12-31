"""Inspect background jobs, GPU utilization, and training progress on Colab."""
from __future__ import annotations

import glob
import os
import subprocess
import torch

JOB_DIR = "/content/jobs"


def status(tail: int = 25):
    print("=== GPU ===", flush=True)
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        print(f"{p.name}  used={(total-free)/1e9:.2f}GB / {total/1e9:.2f}GB", flush=True)
    for pf in sorted(glob.glob(os.path.join(JOB_DIR, "*.pid"))):
        name = os.path.basename(pf)[:-4]
        pid = open(pf).read().strip()
        try:
            os.kill(int(pid), 0)
            alive = True
        except ProcessLookupError:
            alive = False
        log = os.path.join(JOB_DIR, f"{name}.log")
        print(f"\n=== job {name} pid={pid} alive={alive} ===", flush=True)
        if os.path.isfile(log):
            lines = open(log, errors="replace").read().splitlines()
            print("\n".join(lines[-tail:]), flush=True)
    ckpt = "/content/runs/pretrain/latest/train_state.pt"
    if os.path.isfile(ckpt):
        import torch as T
        st = T.load(ckpt, map_location="cpu", weights_only=False)
        print(f"\n=== pretrain checkpoint: step={st['step']} tokens={st['tokens']:,} ===", flush=True)


if __name__ == "__main__":
    status()
