"""Build blind Codex judge panels from frozen replies and restore scores in this directory."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent
MODEL = "gpt-5.6-luna"
EFFORT = "low"
METRICS = ("Correctness","Relevance","Completeness","Context Understanding","Service Quality")
CASES = 371
PHASE = Path("inference_optimizations/outputs/formal")
Q3 = ("baseline","exp1","exp2","exp3","exp4","exp5","exp6","exp7","exp8")
FIXED = tuple(group for group in Q3 if group != "exp4")
COHORTS = {
    "qwen3_8b": {**{g:SOURCE/"outputs"/(g+".jsonl") for g in ("baseline1","baseline2","exp1","exp2","exp3")},
                 **{g:SOURCE/PHASE/(g+".jsonl") for g in ("exp4","exp5","exp6","exp7","exp8")}},
    **{name:{g:SOURCE/name/PHASE/(g+".jsonl") for g in groups}
       for name,groups in (("qwen3_1_7b",Q3),("qwen25_7b_instruct",FIXED),("llama31_8b_instruct",FIXED))},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False,mode="w",encoding="utf-8") as f:
        json.dump(value,f,ensure_ascii=False,indent=2)
    os.replace(f.name,path)


def indexed(record):
    result = {r["id"]:r for r in record}
    if len(record)!=CASES or len(result)!=CASES:
        raise ValueError("Expected exactly 371 unique evaluation units")
    return result


def prepare(cohort):
    dest = ROOT/cohort
    if (dest/"requests.json").is_file():
        print("READY",cohort,flush=True)
        return
    paths = COHORTS[cohort]
    missing = [g for g,p in paths.items() if not p.is_file()]
    if missing:
        print("WAITING",cohort,",".join(missing),flush=True)
        return
    first = read(SOURCE/"configs/eval_lock.json")
    protocol = first["judge_rubric"]
    source_cases = rows(SOURCE/"processed/eval_sealed.jsonl")[:CASES]
    anchor = indexed(rows(SOURCE/"outputs/baseline2.jsonl"))
    groups = {g:indexed(rows(path)) for g,path in paths.items()}
    expected = set(indexed(source_cases))
    if set(anchor)!=expected or any(set(group)!=expected for group in groups.values()):
        raise ValueError("Panel differs from frozen evaluation IDs")
    requests, mapping = [], []
    for case in source_cases:
        ident = case["id"]
        history = anchor[ident]["history"]
        ctx_hash = digest(history)
        if ctx_hash!=anchor[ident]["context_hash"]:
            raise ValueError(f"Original history digest changed for {ident}")
        seen = {}
        for group,data in groups.items():
            row = data[ident]
            if row["context_hash"]!=ctx_hash or row["dialogue_id"]!=case["dialogue_id"]:
                raise ValueError(f"Inconsistent history for {cohort} {group} {ident}")
            answer = row["response"]
            if not isinstance(answer,str) or (not answer.strip() and not row.get("error_status")):
                raise ValueError(f"Missing recorded reply for {cohort} {group} {ident}")
            seen[group] = answer
        alias = {}
        if "exp8" in groups:
            reused = groups["exp8"][ident].get("reused_from")
            if reused in seen and seen[reused]==seen["exp8"]:
                alias["exp8"]=reused
        order = [g for g in groups if g not in alias]
        random.Random(f"{first['seed']}:{ident}").shuffle(order)
        private = {f"C{i+1}":group for i,group in enumerate(order)}
        payload = {"history":history,"reference":case["reference"],
                   "candidates":[{"candidate_id":cid,"response":seen[g]} for cid,g in private.items()]}
        fingerprint = digest({"rubric":protocol,"payload":payload})
        requests.append({"sample_id":ident,"payload_hash":fingerprint,"payload":payload})
        mapping.append({"sample_id":ident,"dialogue_id":case["dialogue_id"],"payload_hash":fingerprint,
                        "mapping":private,"aliases":alias})
    save(dest/"private"/"mapping.json",mapping)
    save(dest/"requests.json",{"cohort":cohort,"model":MODEL,"reasoning_effort":EFFORT,
                                "rubric":protocol,"samples":requests})
    print("READY",cohort,len(requests),len(paths),flush=True)


def finalize(cohort):
    dest = ROOT/cohort
    mapping = read(dest/"private/mapping.json")
    output=[]
    for row in mapping:
        ident=row["sample_id"]
        result=read(dest/"results"/(ident+".json"))
        if result["payload_hash"]!=row["payload_hash"] or result["requested_model"]!=MODEL:
            raise ValueError(f"Result provenance differs for {ident}")
        labels={s["candidate_id"]:s for s in result["scores"]}
        if set(labels)!=set(row["mapping"]):
            raise ValueError(f"Invalid score coverage for {ident}")
        decoded={}
        for cid, group in row["mapping"].items():
            grade=labels[cid]
            decoded[group]={"group":group,"metrics":grade["metrics"],"reason":grade["reason"],
                            "overall":mean(grade["metrics"].values())}
        for alias, group in row["aliases"].items():
            decoded[alias]={**decoded[group],"group":alias,"reused_from":group}
        output.append({"sample_id":ident,"dialogue_id":row["dialogue_id"],"judge":MODEL,
                       "scores":list(decoded.values()),"usage":result["usage"]})
    save(dest/"scores.json",output)
    table=dest/"summary.csv.part"
    with table.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["group","n","overall",*METRICS])
        for group in COHORTS[cohort]:
            v=[s for row in output for s in row["scores"] if s["group"]==group]
            if len(v)!=CASES:raise ValueError(f"Missing samples for {group}")
            writer.writerow([group,len(v),mean(r["overall"] for r in v),
                            *(mean(r["metrics"][m] for r in v) for m in METRICS)])
    table.replace(dest/"summary.csv")
    print("FINALIZED",cohort,CASES,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","finalize"))
    parser.add_argument("cohort",choices=tuple(COHORTS))
    args=parser.parse_args()
    (prepare if args.action=="prepare" else finalize)(args.cohort)
