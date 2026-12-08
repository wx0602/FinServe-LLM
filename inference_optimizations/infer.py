"""Serial BF16 inference with resume, GPU telemetry and bounded Thinking."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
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
        temp = values["temperature.gpu"]
        fan = values["fan.speed"]
        if temp >= CONFIG["stop_temp_c"]:
            raise GPUStopped(f"GPU reached {temp:.0f} C; stopped above thermal limit")
        if temp >= CONFIG["soft_temp_c"] and (fan is None or fan == 0):
            raise GPUStopped("GPU fan telemetry unavailable or zero while hot")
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
        while True:
            self.ensure()
            if time.monotonic() >= end and self.last["temperature.gpu"] < CONFIG["soft_temp_c"]:
                return time.monotonic() - start
            if time.monotonic() - start > max(180, end - start + 120):
                raise GPUStopped("GPU did not cool below the soft temperature threshold")
            time.sleep(0.5)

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


def spec(prompt=False, rag_k=0, thinking=False, reflect=False):
    return {"prompt": prompt, "rag_k": rag_k, "thinking": thinking, "reflect": reflect}


def pilot_variants():
    return {
        "base": spec(), "exp5": spec(prompt=True),
        **{f"rag{k}": spec(rag_k=k) for k in CONFIG["rag_top_k_candidates"]},
        "exp4": spec(thinking=True), "exp7": spec(reflect=True),
    }


def variants(phase):
    if phase == "pilot":
        return pilot_variants()
    if phase == "confirm":
        plan = readj(DIR/"configs/combo_candidate.json")
        return {"base": spec(), "best_single": plan["best_single_spec"], "combination": plan["combination_spec"]}
    lock = require_lock()
    return {"exp5": spec(prompt=True), "exp6": spec(rag_k=lock["rag_k"]),
            "exp4": spec(thinking=True), "exp7": spec(reflect=True), "exp8": lock["combination_spec"]}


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


def checked_final(ids, close_id):
    if close_id not in ids:
        raise RuntimeError("Thinking generation ended without a final reply boundary")
    boundary = len(ids) - 1 - ids[::-1].index(close_id)
    return ids[boundary+1:], boundary


class Generator:
    def __init__(self, watch, need_rag):
        from common import load_model, tokenizer
        import torch
        self.torch = torch
        self.watch = watch
        self.tokenizer = tokenizer()
        self.close_id, = self.tokenizer.encode("</think>", add_special_tokens=False)
        self.open_id, = self.tokenizer.encode("<think>", add_special_tokens=False)
        self.model = load_model()
        self.model.eval()
        self.watch.ensure()
        self.retriever = CleanRetriever() if need_rag else None

    def generate(self, messages, ident, thinking=False, limit=None):
        from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

        torch = self.torch
        tok = self.tokenizer
        close_id, open_id = self.close_id, self.open_id
        thought_limit = CONFIG["thinking_tokens"]
        limit = limit or CONFIG["max_final_tokens"]
        native = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        inputs = tok(native, return_tensors="pt", add_special_tokens=False).to(next(self.model.parameters()).device)
        prompt_len = inputs.input_ids.shape[-1]
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        watch = self.watch
        enforced = {"close_at": None, "forced_close": False, "paced_s": 0.0}
        class GuardedTokens(LogitsProcessor):
            def __call__(self, input_ids, scores):
                watch.ensure()
                n = input_ids.shape[-1] - prompt_len
                if n:
                    if thinking and enforced["close_at"] is None and input_ids[0, -1].item() == close_id:
                        enforced["close_at"] = n
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    time.sleep(CONFIG["token_pace_s"])
                    enforced["paced_s"] += time.perf_counter() - start
                if thinking:
                    boundary = enforced["close_at"]
                    if boundary is None and n >= thought_limit:
                        scores.fill_(-float("inf"))
                        scores[:, close_id] = 0
                        enforced["forced_close"] = True
                    elif boundary is None or n - boundary < 4:
                        scores[:, eos] = -float("inf")
                    if boundary is not None:
                        scores[:, [open_id, close_id]] = -float("inf")
                return scores
        class ReplyLimit(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                boundary = enforced["close_at"]
                return (thinking and boundary is not None
                        and input_ids.shape[-1] - prompt_len - boundary >= limit)
        kwargs = {
            "max_new_tokens": thought_limit + 1 + limit if thinking else limit,
            "do_sample": thinking, "pad_token_id": tok.eos_token_id,
            "logits_processor": LogitsProcessorList([GuardedTokens()]),
            "stopping_criteria": StoppingCriteriaList([ReplyLimit()]),
        }
        if thinking:
            kwargs.update(CONFIG["thinking_sampling"])
            torch.manual_seed(int(hashlib.sha256(f'{CONFIG["seed"]}:{ident}'.encode()).hexdigest()[:8], 16))
        watch.ensure()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        watch.ensure()
        ids = output[0, prompt_len:].tolist()
        if not ids:
            raise RuntimeError("Empty generation")
        final_ids, thinking_n = checked_final(ids, close_id) if thinking else (ids, 0)
        answer = tok.decode(final_ids, skip_special_tokens=True).strip()
        # Also reject literal thought markers that survived token decoding.
        if not answer or re.search(r"</?think\b", answer, flags=re.I):
            raise RuntimeError("No valid customer-facing reply")
        return {"response": answer, "latency_s": seconds, "prompt_tokens": prompt_len,
                "completion_tokens": len(ids), "reasoning_tokens": thinking_n,
                "reply_tokens": len(final_ids), "thinking_forced_close": enforced["forced_close"],
                "paced_s": enforced["paced_s"], "truncated": ids[-1] not in eos}

    def run(self, case, mode):
        history = case["history"]
        system = PROMPT if mode["prompt"] else SYSTEM
        retrieval_s, cooldown_s = 0.0, 0.0
        hits = []
        if mode["rag_k"]:
            start = time.perf_counter()
            text, hits = self.retriever.search(history, mode["rag_k"], case["dialogue_id"])
            text = self.tokenizer.decode(self.tokenizer.encode(text, add_special_tokens=False)[:CONFIG["rag_context_tokens"]])
            system += "\n" + RAG_NOTE + "\n" + text
            retrieval_s = time.perf_counter() - start
        cooldown_s += self.watch.settle()
        one = self.generate([{"role":"system","content":system}, *history], case["id"], mode["thinking"])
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
                "thinking_forced_close":one["thinking_forced_close"], "reflection_status":reflection_status,
                "retrieved_cases":[{"id":h["id"],"dialogue_id":h["dialogue_id"],"similarity":h["similarity"]} for h in hits],
                **({"draft_response":one["response"],"review_response":steps[1]["response"]} if len(steps)>1 else {})}


def run(phase, chassis_fan_confirmed=False):
    if not chassis_fan_confirmed:
        raise SystemExit("Confirm working GPU cooling and use --chassis-fan-confirmed before launching")
    os.environ["CUDA_VISIBLE_DEVICES"] = CONFIG["gpu_uuid"]
    os.environ["FINANCE_BASE_MODEL"] = str(MODEL)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from common import tokenizer, truncate_history
    phasespec = variants(phase)
    cases = formal_cases() if phase == "formal" else validation_splits()[phase]
    if phase != "formal":
        tok = tokenizer()
        for case in cases:
            case["history"] = truncate_history(case["history"], tok)
    whole = {"inputs":checkpoint_fingerprint(), "variants":phasespec,
             "cases":[(c["id"],digest(c["history"])) for c in cases]}
    marker = DIR/f"configs/inference_{phase}.json"
    # Existing records may be reused only for identical inputs and inference code.
    if marker.exists() and readj(marker) != json.loads(json.dumps(whole)):
        raise SystemExit("Cannot resume inference from a different phase configuration")
    if not marker.exists():
        save(marker, whole)
    group_paths = lambda name: OUT/phase/name
    with FileLock(str(DIR/"logs/gpu.lock"), timeout=0):
        try:
            with GPUWatch(phase) as watch:
                generator = Generator(watch, any(mode["rag_k"] for mode in phasespec.values()))
                prior = indexed(readl(ROOT/"outputs/baseline2.jsonl")) if phase=="formal" else {}
                seen_specs = {}
                for group, mode in phasespec.items():
                    print(f"START {phase} {group} {mode}", flush=True)
                    fp = digest(mode)
                    earlier = seen_specs.setdefault(fp,group)
                    for idx, case in enumerate(cases, 1):
                        path = group_paths(group)/(case["id"] + ".json")
                        if path.exists():
                            value = readj(path)
                            if value["context_hash"] != digest(case["history"]) or value["variant"] != mode:
                                raise ValueError(f"Stored response doesn't match the locked context: {path}")
                            continue
                        if earlier != group:
                            value = dict(readj(group_paths(earlier)/path.name), reused_from=earlier)
                        elif phase=="formal" and not any(mode.values()):
                            value = dict(prior[case["id"]], reused_from="historical_baseline2")
                        else:
                            value = generator.run(case, mode)
                        value.update(id=case["id"],dialogue_id=case["dialogue_id"],topic=case["topic"],
                                     context_hash=digest(case["history"]),history=case["history"],variant=mode,group=group)
                        save(path,value)
                        if idx==1 or idx%5==0 or idx==len(cases):
                            print(f"{phase} {group} {idx}/{len(cases)}", flush=True)
                    aggregate = OUT/phase/(group+".jsonl")
                    part = aggregate.with_suffix(".part")
                    with part.open("w",encoding="utf-8") as fh:
                        for case in cases:
                            fh.write(json.dumps(readj(group_paths(group)/(case["id"]+".json")),ensure_ascii=False)+"\n")
                    part.replace(aggregate)
        except Exception as exc:
            save(DIR/f"logs/{phase}_stopped.json",{"type":type(exc).__name__,"message":str(exc),"time":time.time()})
            raise
    save(DIR/f"logs/{phase}_complete.json",{"cases":len(cases),"groups":list(phasespec)})

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=["pilot","confirm","formal"])
    p.add_argument("--chassis-fan-confirmed",action="store_true")
    a=p.parse_args()
    run(a.phase,a.chassis_fan_confirmed)
