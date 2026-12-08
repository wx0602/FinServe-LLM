"""Use the original judge and summarize old and new scores without rewriting old artifacts."""
import argparse
import json
import random

import numpy as np
from plan import CONFIG, DIR, OUT, ROOT, SEED
from plan import checkpoint_fingerprint, formal_cases, indexed, readj, readl, save, validation_splits
from common import digest
from run_inference import settings
from infer import pilot_variants, spec
from pipeline import RUBRIC


def cases_for(phase):
    if phase == "smoke":
        return validation_splits()["pilot"][:1]
    if phase != "formal":
        return validation_splits()[phase]
    refs = indexed(readl(ROOT/"processed/eval_sealed.jsonl"))
    return [dict(case, reference=refs[case["id"]]["reference"]) for case in formal_cases()]


def panel(phase):
    cases = cases_for(phase)
    groups = {group:indexed(readl(OUT/phase/(group+".jsonl"))) for group in settings(phase)}
    expected = set(indexed(cases))
    for group, rows in groups.items():
        if expected != set(rows):
            raise ValueError(f"Unfinished or incompatible {phase} group: {group}")
    for case in cases:
        ident = case["id"]
        first = next(iter(groups.values()))[ident]
        if phase == "formal" and first["history"] != case["history"]:
            raise ValueError(f"Legacy history mismatch for {ident}")
        if {group[ident]["context_hash"] for group in groups.values()} != {digest(first["history"])}:
            raise ValueError(f"Dialogue contexts differ for {ident}")
        order = list(groups)
        random.Random(f"{SEED}:{ident}").shuffle(order)
        mapping = {f"C{i+1}":name for i, name in enumerate(order)}
        answers = [{"candidate_id":cid,"response":groups[name][ident]["response"]} for cid,name in mapping.items()]
        if any(not item["response"].strip() and not groups[mapping[item["candidate_id"]]][ident].get("error_status") for item in answers):
            raise ValueError(f"Empty reply in {ident}")
        yield case,mapping,{"history":first["history"], "reference":case["reference"], "candidates":answers}


def score_matrix(rows):
    result = {}
    for r in rows:
        for value in r["scores"]:
            by_id = result.setdefault(value["group"], {})
            if r["id"] in by_id:
                raise ValueError("Duplicate judged item")
            by_id[r["id"]] = value
    return result


def paired(a, b, metric="overall"):
    if not a or set(a)!=set(b):
        raise ValueError("Unpaired or empty results")
    ids = sorted(a)
    field = lambda row:row["overall"] if metric=="overall" else row["metrics"][metric]
    diff = np.array([field(a[k])-field(b[k]) for k in ids])
    draws = np.random.default_rng(SEED).integers(0,len(ids),(CONFIG["bootstrap_draws"],len(ids)))
    lower,upper=np.quantile(diff[draws].mean(axis=1),[.025,.975])
    return {"n":len(ids),"delta":float(diff.mean()),"lo95":float(lower),"hi95":float(upper)}


def acceptable(stats, correctness):
    return (stats["delta"] >= CONFIG["selection_min_improvement"] and stats["lo95"] > 0
            and correctness["delta"] >= -CONFIG["selection_correctness_tolerance"])


def plan_combination():
    expected = set(indexed(validation_splits()["pilot"]))
    rows = readl(OUT/"pilot/judge.jsonl")
    if set(indexed(rows)) != expected:
        raise ValueError("Complete held-out RoleCS selection judging first")
    data = score_matrix(rows)
    results = {}
    for name, mode in pilot_variants().items():
        if name == "base":
            continue
        accuracy = paired(data[name],data["base"],"Correctness")
        overall = paired(data[name],data["base"])
        results[name] = {"overall":overall,"correctness":accuracy,
                         "qualifies":acceptable(overall,accuracy),"spec":mode}
    rag_groups = [f"rag{k}" for k in CONFIG["rag_top_k_candidates"]]
    best_rag = max(rag_groups,key=lambda name:(results[name]["overall"]["delta"],-results[name]["spec"]["rag_k"]))
    methods = ["exp5",best_rag,"exp7"]
    eligible = [name for name in methods if results[name]["qualifies"]]
    best_single = max(eligible,key=lambda name:results[name]["overall"]["delta"]) if eligible else "base"
    choices = pilot_variants()
    combo = spec()
    for name in eligible:
        for key,value in choices[name].items():
            if value:
                combo[key] = value
    plan = {"selected_rag_k":results[best_rag]["spec"]["rag_k"],"eligible":eligible,
            "best_single":best_single,"best_single_spec":choices[best_single],
            "combination_spec":combo,"results":results,"pilot_score_sha":digest(rows)}
    save(DIR/"configs/combo_candidate.json",plan)
    print("ROLECS_SELECTION",json.dumps({k:plan[k] for k in ("selected_rag_k","eligible","best_single")}),flush=True)


def freeze():
    path = DIR/"configs/formal_lock.json"
    if path.exists():
        print("Formal settings are already frozen.", flush=True)
        return
    plan_combination()
    cand = readj(DIR/"configs/combo_candidate.json")
    final = cand["best_single_spec"]
    confirm = {"decision":"no combination needed"}
    if len(cand["eligible"]) >= 2:
        rows = readl(OUT/"confirm/judge.jsonl")
        if set(indexed(rows)) != set(indexed(validation_splits()["confirm"])):
            raise ValueError("Score the separate RoleCS confirmation split before choosing Exp8")
        grades = score_matrix(rows)
        overall = paired(grades["combination"],grades["best_single"])
        accuracy = paired(grades["combination"],grades["best_single"],"Correctness")
        if acceptable(overall,accuracy):
            final=cand["combination_spec"]
            decision="combination beats best single on confirmation"
        else:
            decision="best single retained after confirmation"
        confirm={"decision":decision,"comparison":overall,"correctness":accuracy,"score_sha":digest(rows)}
    frozen = {"inputs":checkpoint_fingerprint(), "case_ids":[row["id"] for row in formal_cases()],
              "rag_k":cand["selected_rag_k"], "combination_spec":final, "selection":cand,"confirmation":confirm,
              "judge_model":readj(ROOT/"configs/judge_lock.json"),"rubric_hash":digest(RUBRIC)}
    save(path,frozen)
    print(f"LOCKED {len(frozen['case_ids'])} CSConv cases; Exp8={final}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("select", "freeze"))
    action = parser.parse_args().action
    (plan_combination if action == "select" else freeze)()
