"""Serial BF16 inference with native Qwen2.5 chat formatting and GPU telemetry."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from filelock import FileLock
from plan import CONFIG, DIR, MODEL, NEW, OUT, PROMPT, RAG_NOTE, REVIEW, ROOT, SYSTEM
from plan import checkpoint_fingerprint, formal_cases, indexed, readj, readl, require_lock, save, validation_splits
from common import digest


class GPUStopped(RuntimeError):
    pass


class GPUWatch:
    fields = ("uuid", "temperature.gpu", "power.draw", "memory.used", "memory.free",
              "utilization.gpu", "fan.speed")

    def __init__(self, phase):
        self.phase = phase
        self.last = {}
        self.fault = None
        self.closed = threading.Event()
        self.log_path = DIR/"logs/gpu_telemetry.jsonl"

    def query(self):
        cmd = ["nvidia-smi", "--id=" + CONFIG["gpu_uuid"],
               "--query-gpu=" + ",".join(self.fields), "--format=csv,noheader,nounits"]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=4)
        row = next(csv.reader(out.stdout.splitlines(), skipinitialspace=True))
        if len(row) != len(self.fields) or row[0] != CONFIG["gpu_uuid"]:
            raise GPUStopped("GPU telemetry device identity mismatch")
        def number(value):
            return None if value.strip() in {"N/A", "[N/A]", "[Not Supported]"} else float(value)
        values = {k:number(x.strip()) for k,x in zip(self.fields[1:], row[1:])}
        if values["temperature.gpu"] is None:
            raise GPUStopped("GPU temperature unavailable")
        sample = {"epoch_s": time.time(), "phase": self.phase, "gpu_uuid": row[0], **values}
        self.last = sample
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sample) + "\n")
        return values

    def watch(self):
        while not self.closed.wait(1.0):
            try:
                self.query()
            except (GPUStopped, subprocess.SubprocessError, OSError, ValueError, StopIteration) as exc:
                self.fault = str(exc)
                return

    def ensure(self):
        if self.fault:
            raise GPUStopped(self.fault)
        if time.time() - self.last.get("epoch_s", 0) > 6:
            raise GPUStopped("GPU telemetry is stale")

    def settle(self, prior_generation_s=0.0):
        start = time.monotonic()
        end = start + max(CONFIG["min_sample_cooldown_s"],
                          prior_generation_s * CONFIG["sample_cooldown_generation_fraction"])
        while time.monotonic() < end:
            self.ensure()
            time.sleep(min(0.5, max(0.0, end - time.monotonic())))
        self.ensure()
        return time.monotonic() - start

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        processes = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=4,
        )
        if CONFIG["gpu_uuid"] in processes.stdout:
            raise GPUStopped("Selected GPU already has a compute process")
        if self.query()["memory.free"] < 20000:
            raise GPUStopped("Selected GPU has less than 20 GB free before model load")
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.closed.set()
        self.thread.join(timeout=5)


def spec(prompt=False, rag_k=0, reflect=False, legacy_rag=False):
    return {"prompt": prompt, "rag_k": rag_k, "reflect": reflect, "legacy_rag":legacy_rag}


def pilot_variants():
    return {
        "base": spec(), "exp5": spec(prompt=True),
        **{f"rag{k}": spec(rag_k=k) for k in CONFIG["rag_top_k_candidates"]},
        "exp7": spec(reflect=True),
    }


def variants(phase):
    if phase == "pilot":
        return pilot_variants()
    if phase == "confirm":
        plan = readj(DIR/"configs/combo_candidate.json")
        return {"base": spec(), "best_single": plan["best_single_spec"], "combination": plan["combination_spec"]}
    lock = require_lock()
    return {"exp5": spec(prompt=True), "exp6": spec(rag_k=lock["rag_k"]),
            "exp7": spec(reflect=True), "exp8": lock["combination_spec"]}


class CleanRetriever:
    def __init__(self):
        from rag import Retriever
        self.old = Retriever()
        audit = readj(DIR/"configs/audit.json")
        self.blocked = set(audit["blocked_train_ids"])
        self.blocked.update(d["id"] for d in readl(ROOT/"processed/val.jsonl"))
        train = {d["id"] for d in readl(ROOT/"processed/train.jsonl")}
        if len(self.old.cases) != self.old.index.ntotal or {x["dialogue_id"] for x in self.old.cases} - train:
            raise ValueError("Index cannot be joined to the existing RoleCS training split")

    def search(self, history, k, exclude):
        query = "\n".join(m["content"] for m in history[-3:])
        vector = self.old.encoder.encode(
            ["为这个句子生成表示以用于检索相关文章：" + query], normalize_embeddings=True,
        ).astype("float32")
        hits = []
        k_search = min(self.old.index.ntotal, max(40, k * 8))
        distance, indices = self.old.index.search(vector, k_search)
        suffix = query[-500:]
        for score, i in zip(distance[0], indices[0]):
            if i < 0:
                continue
            row = self.old.cases[int(i)]
            if row["dialogue_id"] in self.blocked or row["dialogue_id"] == exclude or row["query"] == suffix:
                continue
            hits.append(dict(row, similarity=float(score)))
            if len(hits) == k:
                break
        if len(hits) != k:
            raise ValueError("Insufficient admissible RoleCS hits")
        text = "\n\n".join(f"案例{i}：客户：{row['query']}\n历史客服回复：{row['answer']}"
                           for i, row in enumerate(hits, 1))
        return text, hits


class Generator:
    def __init__(self, watch, need_rag):
        from common import load_model, tokenizer
        import torch
        self.torch = torch
        self.watch = watch
        self.tokenizer = tokenizer()
        self.model = load_model()
        self.model.eval()
        self.watch.ensure()
        self.retriever = CleanRetriever() if need_rag else None

    def generate(self, messages, ident, limit=None):
        from transformers import LogitsProcessor, LogitsProcessorList

        torch = self.torch
        tok = self.tokenizer
        limit = limit or CONFIG["max_final_tokens"]
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(rendered, return_tensors="pt", add_special_tokens=False).to(next(self.model.parameters()).device)
        prompt_len = inputs.input_ids.shape[-1]
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos)
        watch = self.watch
        paced_s = 0.0
        class PacedTokens(LogitsProcessor):
            def __call__(self, input_ids, scores):
                nonlocal paced_s
                watch.ensure()
                if input_ids.shape[-1] > prompt_len:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    time.sleep(CONFIG["token_pace_s"])
                    paced_s += time.perf_counter() - start
                return scores
        watch.ensure()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False,
                                         pad_token_id=tok.eos_token_id,
                                         logits_processor=LogitsProcessorList([PacedTokens()]))
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        watch.ensure()
        ids = output[0, prompt_len:].tolist()
        text = tok.decode(ids, skip_special_tokens=True).strip()
        return {"response":text, "latency_s":seconds, "prompt_tokens":prompt_len,
                "completion_tokens":len(ids), "reasoning_tokens":0,
                "paced_s":paced_s, "truncated":bool(len(ids) == limit and ids[-1] not in eos),
                "error_status":None if text else "empty_generation"}

    def run(self, case, mode):
        history = case["history"]
        system = PROMPT if mode["prompt"] else SYSTEM
        retrieval_s, cooldown_s = 0.0, 0.0
        hits = []
        if mode["rag_k"]:
            start = time.perf_counter()
            if mode.get("legacy_rag"):
                text, hits = self.retriever.old.search(history, mode["rag_k"])
                text = self.tokenizer.decode(self.tokenizer.encode(text, add_special_tokens=False)[:CONFIG["rag_context_tokens"]])
            else:
                text, hits = self.retriever.search(history, mode["rag_k"], case["dialogue_id"])
            text = self.tokenizer.decode(self.tokenizer.encode(text, add_special_tokens=False)[:CONFIG["rag_context_tokens"]], skip_special_tokens=mode.get("legacy_rag", False))
            system += "\n" + RAG_NOTE + "\n" + text
            retrieval_s = time.perf_counter() - start
        cooldown_s += self.watch.settle()
        one = self.generate([{"role":"system","content":system}, *history], case["id"])
        response = one["response"]
        steps = [one]
        reflection_status = "disabled"
        if mode["reflect"]:
            cooldown_s += self.watch.settle(one["latency_s"])
            payload = json.dumps({"history": history, "draft": response}, ensure_ascii=False)
            two = self.generate([{"role":"system","content":REVIEW},{"role":"user","content":payload}],
                                case["id"] + ":review", limit=CONFIG["reflection_max_tokens"])
            steps.append(two)
            head, _, body = two["response"].partition("\n")
            if head.strip() == "REWRITE" and body.strip() and not two["truncated"]:
                response = body.strip()
                reflection_status = "rewritten"
            elif two["response"].strip() == "KEEP":
                reflection_status = "kept"
            else:
                reflection_status = "invalid_review_kept_draft"
        cooldown_s += self.watch.settle(steps[-1]["latency_s"])
        numeric = ("latency_s","prompt_tokens","completion_tokens","reasoning_tokens","paced_s")
        stats = {key: sum(step[key] for step in steps) for key in numeric}
        return {"response":response, **stats, "retrieval_s":retrieval_s, "cooldown_s":cooldown_s,
                "wall_latency_s":stats["latency_s"] + retrieval_s + cooldown_s,
                "truncated":any(step["truncated"] for step in steps),
                "reflection_status":reflection_status, "error_status":one["error_status"] or (steps[1]["error_status"] if len(steps)>1 else None),
                "retrieved_cases":[{"id":h["id"],"dialogue_id":h["dialogue_id"],"similarity":h["similarity"]} for h in hits],
                **({"draft_response":one["response"],"review_response":steps[1]["response"]} if len(steps)>1 else {})}
