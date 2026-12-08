"""Generate Llama replies on predetermined validation and formal contexts."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import os
import time

from filelock import FileLock

from common import digest
from inference_optimizations.infer import GPUWatch, Generator, spec, variants
from inference_optimizations.plan import CONFIG, OUT, ROOT, file_hash, formal_cases, indexed
from inference_optimizations.plan import readj, require_lock, save, validation_splits

NAME = "Llama-3.1-8B-Instruct"
GROUPS = ("baseline", "exp1", "exp2", "exp3", "exp5", "exp6", "exp7", "exp8")
ADAPTERS = {"exp1": "sft", "exp2": "dpo", "exp3": "dpo"}

def cases_for(phase):
    if phase in ("formal", "formal-fixed"):
        return formal_cases()
    splits = validation_splits()
    return splits["pilot"][:1] if phase == "smoke" else splits[phase]

def settings(phase):
    if phase in ("pilot", "confirm"):
        return variants(phase)
    modes = {
        "baseline": spec(), "exp5": spec(prompt=True), "exp6": spec(rag_k=5),
        "exp7": spec(reflect=True),
        "exp1": spec(), "exp2": spec(), "exp3": spec(rag_k=3, legacy_rag=True),
    }
    if phase == "formal":
        modes["exp8"] = require_lock()["combination_spec"]
    return modes

def adapter_files(phase, modes):
    info = {}
    for stage in {ADAPTERS[g] for g in modes if g in ADAPTERS}:
        name = stage + ("_smoke" if phase == "smoke" else "")
        path = ROOT / "adapters" / name
        if not (ROOT / f"outputs/{name}_summary.json").is_file():
            raise RuntimeError(f"Finish {name} training first")
        info[stage] = (path, file_hash(path / "adapter_model.safetensors"))
    return info

def select_adapter(generator, stage, adapters, active):
    if stage is None:
        return generator.model.disable_adapter() if active else nullcontext()
    from peft import PeftModel
    if stage not in active:
        path = adapters[stage][0]
        if active:
            generator.model.load_adapter(str(path), adapter_name=stage, is_trainable=False)
        else:
            generator.model = PeftModel.from_pretrained(generator.model, str(path),
                                                       adapter_name=stage, is_trainable=False)
        active.add(stage)
    generator.model.set_adapter(stage)
    generator.model.eval()
    return nullcontext()

def run(phase):
    output_phase = "formal" if phase == "formal-fixed" else phase
    manifest = readj(ROOT / "model_data_manifest.json")
    cases = cases_for(phase)
    modes = settings(phase)
    aliases = {}
    if phase == "formal":
        aliases["exp8"] = next((g for g, mode in modes.items()
                                if g in ("baseline", "exp5", "exp6", "exp7")
                                and mode == modes["exp8"]), None)
    adapters = adapter_files(phase, modes)
    todo = []
    completed = {}
    signature_inputs = {"runtime": CONFIG, "model": manifest["model_version"],
                        "code": [file_hash(Path(__file__)), file_hash(ROOT / "inference_optimizations/infer.py"), file_hash(ROOT/"llama_chat.py")],
                        "inputs": manifest["inputs"]}
    if output_phase == "formal":
        signatures = {group:digest({**signature_inputs, "method":mode,
                                    "adapter":adapters[ADAPTERS[group]][1] if group in ADAPTERS else None,
                                    "reused_from":aliases.get(group)})
                      for group,mode in modes.items()}
        protocol = {
            "cases":[{"id":case["id"],"context_hash":digest(case["history"])} for case in cases],
            "methods":{group:{"spec":mode,"settings_hash":signatures[group]}
                       for group,mode in modes.items() if group != "exp8"},
        }
        path = ROOT / "configs/fixed_generation_lock.json"
        if path.exists() and readj(path) != protocol:
            raise RuntimeError("The fixed formal generation protocol has changed")
        if not path.exists():
            save(path,protocol)
    else:
        signature = digest({**signature_inputs,"modes":modes,"aliases":aliases,
                            "adapters":{k:v[1] for k,v in adapters.items()}})
        signatures = dict.fromkeys(modes,signature)
    for case in cases:
        for group in modes:
            path = OUT / output_phase / "samples" / group / f'{case["id"]}.json'
            context_hash = digest(case["history"])
            if path.exists():
                row = readj(path)
                if row["context_hash"] != context_hash or row["settings_hash"] != signatures[group]:
                    raise RuntimeError(f"Resume input mismatch for {path}")
                completed[group,case["id"]] = row
            else:
                todo.append((group, case, path, context_hash))
    generator = None
    if any(not aliases.get(group) for group, *_ in todo):
        os.environ["CUDA_VISIBLE_DEVICES"] = CONFIG["gpu_uuid"]
        with FileLock(ROOT / "logs/gpu.lock", timeout=-1), GPUWatch(phase) as watch:
            active = set()
            try:
                generator = Generator(watch, any(mode["rag_k"] for mode in modes.values()))
                for group, case, path, context_hash in todo:
                    if aliases.get(group):
                        continue
                    stage = ADAPTERS.get(group)
                    try:
                        with select_adapter(generator, stage, adapters, active):
                            response = generator.run(case, modes[group])
                    except Exception as exc:
                        save(OUT / output_phase / "errors" / group / (case["id"] + f".{time.time_ns()}.json"),
                             {"sample_id": case["id"], "experiment_group": group, "type": type(exc).__name__,
                              "error": str(exc), "context_hash": context_hash})
                        raise
                    row = {"id":case["id"], "sample_id":case["id"], "dialogue_id":case["dialogue_id"],
                           "topic":case["topic"], "model_name":NAME, "model_version":manifest["model_version"],
                           "adapter_sha256":adapters[stage][1] if stage else None,
                           "experiment_group":group, "history":case["history"], "context_hash":context_hash,
                           "settings_hash":signatures[group], "method":modes[group], "model_calls":2 if modes[group]["reflect"] else 1,
                           "generation_api_cost_cny":0.0, "error_status":None, **response}
                    save(path, row)
                    completed[group,case["id"]] = row
                    print("GENERATED", phase, group, case["id"], flush=True)
            finally:
                if generator is not None:
                    torch = generator.torch
                    del generator
                    gc.collect()
                    torch.cuda.empty_cache()
    for group, case, path, _ in todo:
        if source := aliases.get(group):
            row = {**completed[source,case["id"]], "experiment_group":group, "reused_from":source,
                   "is_baseline_fallback":source == "baseline", "new_model_calls":0,
                   "settings_hash":signatures[group]}
            completed[group,case["id"]] = row
            save(path, row)
    for group in modes:
        dest = OUT / output_phase / (group + ".jsonl")
        part = dest.with_suffix(".jsonl.part")
        with part.open("w", encoding="utf-8") as fp:
            for case in cases:
                fp.write(json.dumps(completed[group,case["id"]], ensure_ascii=False) + "\n")
        part.replace(dest)
    print("GENERATION_COMPLETE", phase, len(cases), len(modes), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("smoke", "pilot", "confirm", "formal-fixed", "formal"))
    phase = parser.parse_args().phase
    if phase in ("formal-fixed", "formal"):
        with FileLock(ROOT / "logs/formal_generation.lock"):
            run(phase)
    else:
        run(phase)
