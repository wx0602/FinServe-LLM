"""Run one training child at a time and supervise the selected physical GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock

from common import ROOT, writej
from inference_optimizations.infer import GPUWatch

def run(stage, smoke):
    name = stage + ("_smoke" if smoke else "")
    summary = ROOT / f"outputs/{name}_summary.json"
    adapter = ROOT / f"adapters/{name}/adapter_model.safetensors"
    log_path = ROOT / f"logs/{name}.log"
    if summary.is_file() and adapter.is_file() and adapter.stat().st_size:
        print("Already complete:", name, flush=True)
        return
    with GPUWatch(name) as watch, log_path.open("ab", buffering=0) as log:
        watch.settle()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": watch.last["gpu_uuid"],
               "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"}
        args = [sys.executable, "-u", str(ROOT / "train.py"), stage]
        if smoke:
            args.append("--smoke")
        start = time.monotonic()
        child = subprocess.Popen(args, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        failure = None
        try:
            while child.poll() is None:
                watch.ensure()
                time.sleep(1)
            watch.ensure()
            if child.returncode:
                raise RuntimeError(f"Training child exited {child.returncode}. See {log_path}")
        except BaseException as exc:
            failure = str(exc)
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            raise
        finally:
            elapsed = time.monotonic() - start
            usage = {"phase": name, "gpu_uuid": env["CUDA_VISIBLE_DEVICES"],
                     "gpu_count": 1, "process_seconds": elapsed, "gpu_hours": elapsed / 3600,
                     "returncode": child.returncode, "error": failure}
            with (ROOT / "logs/training_attempts.jsonl").open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(usage) + "\n")
            if failure is None and child.returncode == 0:
                writej(ROOT / f"outputs/{name}_usage.json", usage)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "dpo", "both"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and not (ROOT / "configs/judge_lock.json").is_file():
        raise RuntimeError("Finish and import one real, version-verified Judge smoke response before full training.")
    with FileLock(ROOT / "logs/gpu.lock", timeout=0):
        for stage in ("sft", "dpo") if args.stage == "both" else (args.stage,):
            run(stage, args.smoke)
