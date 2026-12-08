"""Wait for the selected GPU when the current generation phase needs it."""
import argparse
import subprocess
import sys
import time

from filelock import FileLock

from inference_optimizations.plan import CONFIG, OUT, ROOT
from run_inference import settings


def needs_gpu(phase):
    if phase != "formal":
        return True
    modes = settings(phase)
    reusable = any(mode == modes["exp8"] for group, mode in modes.items()
                   if group in {"baseline", "exp5", "exp6", "exp7"})
    fixed = all((OUT / "formal" / (group + ".jsonl")).is_file()
                for group in modes if group != "exp8")
    return not (reusable and fixed)


def run(phase):
    command = [sys.executable, "-u", str(ROOT / "run_inference.py"), phase]
    if not needs_gpu(phase):
        subprocess.run(command, check=True, cwd=ROOT)
        return
    uuid = CONFIG["gpu_uuid"]
    locks = ROOT.parent / ".finance_gpu_locks"
    locks.mkdir(exist_ok=True)
    with FileLock(locks / (uuid + ".lock")):
        def busy():
            query = subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                             "--format=csv,noheader"],text=True,timeout=5)
            return uuid in query.split()
        if busy():
            print("WAITING_FOR_GPU",uuid,flush=True)
            while busy():
                time.sleep(20)
        subprocess.run(command, check=True, cwd=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("confirm","formal"))
    run(parser.parse_args().phase)
