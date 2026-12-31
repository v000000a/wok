"""Wait for data prep to finish, then launch pretraining automatically on Colab."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, "/content")
from scripts.colab_job import launch

PRE_META = "/content/data/pretrain/meta.json"
SFT_META = "/content/data/sft/meta.json"
PIDFILE = "/content/jobs/prep.pid"


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main():
    target = 500_000_000
    while True:
        pre_ok = os.path.isfile(PRE_META) and json.load(open(PRE_META)).get("total_tokens", 0) >= target
        sft_ok = os.path.isfile(SFT_META)
        prep_running = os.path.isfile(PIDFILE) and alive(int(open(PIDFILE).read().strip()))
        if (pre_ok and sft_ok) or not prep_running:
            print(f"[pipeline] prep finished or stopped: pre_ok={pre_ok} sft_ok={sft_ok}", flush=True)
            break
        time.sleep(20)

    launch("pretrain", [sys.executable, "-m", "wok.train",
                        "--config", "small",
                        "--data-dir", "/content/data/pretrain",
                        "--tokenizer", "/content/data/tokenizer/tokenizer.json",
                        "--out-dir", "/content/runs/pretrain",
                        "--batch-size", "4", "--grad-accum", "4",
                        "--lr", "3e-4", "--warmup-steps", "200",
                        "--max-tokens", "500_000_000",
                        "--time-budget", "3300",
                        "--save-every", "250", "--log-every", "10",
                        "--workers", "2"])


if __name__ == "__main__":
    main()
