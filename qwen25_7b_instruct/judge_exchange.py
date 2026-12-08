"""Prepare anonymous panels and attach completed Judge records on the experiment server."""
import argparse
import json

from filelock import FileLock
from common import digest
from inference_optimizations.plan import OUT, ROOT, readj, readl, save
from pipeline import RUBRIC, parse_scores
from run_inference import settings
from inference_optimizations.score import panel

MAX_TOKENS = 1400
JUDGE_SETTINGS = {"temperature": 0, "thinking": {"type": "disabled"},
                  "response_format": {"type":"json_object"}, "max_tokens":MAX_TOKENS}

def prepare(phase):
    request_dir = OUT / phase / "judge_exchange"
    rows = []
    duplicates = {}
    if phase == "formal":
        recorded = readl(OUT / phase / "exp8.jsonl")
        sources = {row.get("reused_from") for row in recorded}
        if len(sources) != 1:
            raise ValueError("An Exp8 configuration must apply to the whole panel")
        source, = sources
        if source:
            duplicates["exp8"] = source
    for case, mapping, payload in panel(phase):
        for alias, source in duplicates.items():
            reverse = {v:k for k,v in mapping.items()}
            equivalents = {c["candidate_id"]:c["response"] for c in payload["candidates"]}
            if equivalents[reverse[alias]] != equivalents[reverse[source]]:
                raise ValueError("A reused Exp8 reply differed from its source")
            mapping.pop(reverse[alias])
        if duplicates:
            payload["candidates"] = [c for c in payload["candidates"] if c["candidate_id"] in mapping]
        messages = [{"role":"system", "content":RUBRIC},
                    {"role":"user", "content":json.dumps(payload, ensure_ascii=False)}]
        ident = case["id"]
        rows.append({"sample_id":ident, "payload_hash":digest(messages), "messages":messages})
        save(OUT / phase / "private_mapping" / (ident + ".json"),
             {"mapping":mapping, "reused_groups":duplicates, "payload_hash":digest(messages), "case_id":ident,
              "dialogue_id":case["dialogue_id"], "topic":case["topic"]})
    lock_path = ROOT / "configs/judge_lock.json"
    if phase != "smoke" and not lock_path.is_file():
        raise RuntimeError("The authenticated Judge identity and rates must be frozen after smoke")
    lock = readj(lock_path) if lock_path.is_file() else None
    package = {"phase":phase, "settings":JUDGE_SETTINGS, "rubric_sha256":digest(RUBRIC),
               "requests":rows, "judge_lock":lock}
    save(request_dir / "requests.json", package)
    print("PANEL_PREPARED", phase, len(rows), len(settings(phase)), flush=True)

def restore(phase):
    directory = OUT / phase / "judge_exchange"
    package = readj(directory / "requests.json")
    seen = set()
    out = OUT / phase / "judge.jsonl"
    part = out.with_suffix(".jsonl.part")
    with part.open("w", encoding="utf-8") as fp:
        for item in package["requests"]:
            ident = item["sample_id"]
            mapping = readj(OUT / phase / "private_mapping" / (ident + ".json"))
            record = readj(directory / "results" / (ident + ".json"))
            if ident in seen or record["payload_hash"] != item["payload_hash"] or mapping["payload_hash"] != item["payload_hash"]:
                raise ValueError(f"Incompatible or duplicate judge output {ident}")
            if package["judge_lock"] and record["judge_lock"] != package["judge_lock"]:
                raise ValueError(f"Judge identity or settings differ for {ident}")
            scores = parse_scores(record["response"], mapping["mapping"])
            private = {cid:group for cid, group in mapping["mapping"].items()}
            values = [{**score,"group":private[score["candidate_id"]]} for score in scores]
            for alias, source in mapping.get("reused_groups", {}).items():
                grade = next(score for score in values if score["group"] == source)
                values.append({**grade, "group":alias, "reused_from":source})
            row = {"id":ident,"dialogue_id":mapping["dialogue_id"],"topic":mapping["topic"],
                   "payload_hash":record["payload_hash"],"candidate_mapping":private,"scores":values,
                   "judge":{key:value for key,value in record.items() if key != "response"}}
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            seen.add(ident)
    part.replace(out)
    if phase == "smoke":
        first = readj(directory / "results" / (package["requests"][0]["sample_id"] + ".json"))
        lock = dict(first["judge_lock"])
        fingerprint = first.get("system_fingerprint")
        if lock.get("revision_source_kind") == "official_model_mapping":
            if not fingerprint:
                raise RuntimeError("Official Judge response did not include its backend fingerprint")
            lock["system_fingerprint"] = fingerprint
        lock["smoke_payload_hash"] = first["payload_hash"]
        lock["rubric_sha256"] = package["rubric_sha256"]
        lock["settings"] = package["settings"]
        save(ROOT / "configs/judge_lock.json", lock)
    print("JUDGE_IMPORTED", phase, len(seen), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "restore"))
    parser.add_argument("phase", choices=("smoke", "pilot", "confirm", "formal"))
    arguments = parser.parse_args()
    with FileLock(ROOT / f"logs/judge_{arguments.phase}.lock", timeout=0):
        (prepare if arguments.action == "prepare" else restore)(arguments.phase)
