"""Select the coolest eligible idle RTX 3090 for the formal single-card run."""
import csv
import subprocess

from inference_optimizations.plan import ROOT, readj, save


def main():
    target = ROOT / "configs" / "formal_gpu.json"
    if target.is_file():
        selected = readj(target)
    else:
        text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,temperature.gpu,memory.free",
                                        "--format=csv,noheader,nounits"], text=True, timeout=5)
        active = set(subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid",
                                              "--format=csv,noheader"],text=True,timeout=5).split())
        candidates = [{"index":int(index),"uuid":uuid.strip(),"name":name.strip(),"temperature_c":int(temp),
                       "memory_free_mib":int(free),"compute_idle":uuid.strip() not in active}
                      for index, uuid, name, temp, free in csv.reader(text.splitlines(),skipinitialspace=True)]
        selected = min((r for r in candidates
                        if "RTX 3090" in r["name"] and r["compute_idle"] and r["memory_free_mib"]>=20000),
                       key=lambda r:(r["temperature_c"],-r["memory_free_mib"]),default=None)
        if selected is None:
            raise RuntimeError("No idle RTX 3090 with sufficient free memory is available")
        selected = {**selected,"selection":"Lowest temperature among idle eligible GPUs",
                    "observed_gpus":candidates}
        save(target,selected)
    print("FORMAL_GPU",selected["index"],selected["temperature_c"],selected["uuid"],flush=True)


if __name__ == "__main__":
    main()
