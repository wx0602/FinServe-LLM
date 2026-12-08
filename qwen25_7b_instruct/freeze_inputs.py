"""Hash reused data, retrieval assets, and the complete model snapshot."""
import importlib.metadata
import json
from pathlib import Path

from common import MODEL, ROOT, digest
from inference_optimizations.plan import formal_cases, file_hash, save

if __name__ == "__main__":
    model = {p.relative_to(MODEL).as_posix(): file_hash(p)
             for p in sorted(Path(MODEL).rglob("*")) if p.is_file() and ".cache" not in p.parts}
    data = [*[f"processed/{name}.jsonl" for name in ("train","val","preferences_train","preferences_val","eval_sealed")],
            "rag/manifest.json", "rag/cases.jsonl", "rag/index.faiss"]
    hashes = {name: file_hash(ROOT / name) for name in data}
    versions = {name: importlib.metadata.version(name) for name in
                ("torch","transformers","peft","trl","faiss-cpu","sentence-transformers","datasets")}
    cases = formal_cases()
    save(ROOT / "model_data_manifest.json",
         {"model_version":"qwen2.5-7b-instruct-sha256:" + digest(model), "model_files":model,
          "model_path":MODEL, "inputs":hashes, "versions":versions,
          "cases":[{"id":c["id"],"dialogue_id":c["dialogue_id"],"context_hash":digest(c["history"])} for c in cases]})
    print("MANIFEST_COMPLETE", len(model), len(cases), flush=True)
