"""Use the original judge and summarize old and new scores without rewriting old artifacts."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import os
import random
from pathlib import Path

import numpy as np
from plan import CONFIG, DIR, LEGACY, METRICS, NEW, OUT, ROOT, SEED
from plan import checkpoint_fingerprint, formal_cases, indexed, old_lock, readj, readl, save, validation_splits
from common import digest
from infer import pilot_variants, spec, variants
from pipeline import RUBRIC, score_candidates


def cases_for(phase):
    if phase != "formal":
        return validation_splits()[phase]
    refs = indexed(readl(ROOT/"processed/eval_sealed.jsonl"))
    return [dict(case, reference=refs[case["id"]]["reference"]) for case in formal_cases()]


def panel(phase):
    cases = cases_for(phase)
    groups = {group:indexed(readl(OUT/phase/(group+".jsonl"))) for group in variants(phase)}
    expected = set(indexed(cases))
    if phase == "formal":
        groups["anchor"] = indexed(readl(ROOT/"outputs/baseline2.jsonl"))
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
        if any(not item["response"].strip() for item in answers):
            raise ValueError(f"Empty reply in {ident}")
        yield case,mapping,{"history":first["history"], "reference":case["reference"], "candidates":answers}


def spent():
    return sum(r["charged_or_reserved_cny"] for r in readl(ROOT/"logs/api_costs.jsonl"))


def new_api():
    import api_client
    original = api_client.is_safe_offpeak
    def offpeak(now=None):
        tz = timezone(timedelta(hours=8))
        china = now.astimezone(tz) if now else datetime.now(tz)
        return china.weekday() >= 5 or original(china)
    api_client.is_safe_offpeak = offpeak
    api = api_client.BudgetAPI()
    api.cfg["budget_cny"] = CONFIG["total_budget_cny"]
    api.cfg["stop_at_cny"] = CONFIG["stop_budget_cny"]
    return api


def judge(phase):
    lock = old_lock()
    api = new_api()
    model = lock["api_config"]["judge_model"]
    directory = OUT/phase/"judge"
    entries = list(panel(phase))
    byte_counts = [len(json.dumps(payload,ensure_ascii=False).encode()) for _,_,payload in entries]
    print(f"{phase}: {len(entries)} cases, payload bytes {sum(byte_counts)}, starting spend {spent():.4f} CNY",flush=True)
    for i,(case,mapping,payload) in enumerate(entries,1):
        ident = case["id"]
        key = digest(payload)
        path = directory/(ident+".json")
        if path.exists():
            if readj(path)["payload_hash"] != key:
                raise ValueError(f"Captured judge output refers to different text for {ident}")
            continue
        save(directory/"inputs"/(ident+".json"),payload)
        cache = directory/"raw"/(ident+"_"+key[:12]+".json")
        cache.parent.mkdir(parents=True, exist_ok=True)
        messages = [{"role":"system","content":RUBRIC},
                    {"role":"user","content":json.dumps(payload,ensure_ascii=False)}]
        scores = score_candidates(api,model,messages,mapping,cache,1400,"no_training_"+phase)
        if scores is None:
            raise RuntimeError(f"Judge returned invalid output for {ident}; original replies and API result retained")
        save(path,{"id":ident,"dialogue_id":case["dialogue_id"],"topic":case["topic"],
                   "candidate_mapping":mapping,"payload_hash":key,
                   "scores":[{**s,"group":mapping[s["candidate_id"]]} for s in scores]})
        if i==1 or i%10==0 or i==len(entries):
            print(f"JUDGED {phase} {i}/{len(entries)} cumulative ¥{spent():.3f}",flush=True)
    part = OUT/phase/"judge.jsonl.part"
    with part.open("w",encoding="utf-8") as fh:
        for case,_,_ in entries:
            fh.write(json.dumps(readj(directory/(case["id"]+".json")),ensure_ascii=False)+"\n")
    part.replace(OUT/phase/"judge.jsonl")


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
    methods = ["exp5",best_rag,"exp4","exp7"]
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
        raise RuntimeError("Formal settings are already frozen")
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
              "judge_model":old_lock()["api_config"]["judge_model"],"rubric_hash":digest(RUBRIC)}
    save(path,frozen)
    print(f"LOCKED {len(frozen['case_ids'])} CSConv cases; Exp8={final}",flush=True)


def writecsv(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report():
    from plan import require_lock
    lock = require_lock()
    old = readl(ROOT/"outputs/judge.jsonl")
    new = readl(OUT/"formal/judge.jsonl")
    expected = set(lock["case_ids"])
    if set(indexed(old)) != expected or set(indexed(new)) != expected:
        raise ValueError("Cannot publish a ten-way comparison with missing cases")
    before, after = score_matrix(old), score_matrix(new)
    if set(before) != set(LEGACY) or set(after) != set(NEW)|{"anchor"}:
        raise ValueError("Missing groups or baseline anchor")
    detailed = []
    summaries, comparisons = [], []
    report_dir = OUT/"results"
    report_dir.mkdir(parents=True,exist_ok=True)
    for group in (*LEGACY,*NEW):
        main = group in NEW
        scores = (after if main else before)[group]
        raw = indexed(readl((OUT/"formal" if main else ROOT/"outputs")/(group+".jsonl")))
        if set(scores) != expected or set(raw) != expected:
            raise ValueError(f"Mismatched records for {group}")
        use = list(raw.values())
        values = np.array([scores[ident]["overall"] for ident in sorted(scores)])
        boot = np.random.default_rng(SEED).integers(0,len(values),(CONFIG["bootstrap_draws"],len(values)))
        low,high=np.quantile(values[boot].mean(axis=1),[.025,.975])
        stats = {
            "group":group,
            "judge_panel":"new_with_anchor" if main else "historical",
            "n":len(scores), "Overall Score":float(values.mean()),
            "Overall CI lower":float(low), "Overall CI upper":float(high),
            **{m:float(np.mean([row["metrics"][m] for row in scores.values()])) for m in METRICS},
            "mean_generation_s":float(np.mean([r["latency_s"] for r in use])),
            "mean_total_latency_s":float(np.mean([r.get("wall_latency_s",r["latency_s"]+r.get("retrieval_s",0)) for r in use])),
            "mean_prompt_tokens":float(np.mean([r["prompt_tokens"] for r in use])),
            "mean_completion_tokens":float(np.mean([r["completion_tokens"] for r in use])),
            "mean_reasoning_tokens":float(np.mean([r.get("reasoning_tokens",0) for r in use])),
            "truncated":sum(r["truncated"] for r in use),
            "reused_replies":sum(bool(r.get("reused_from")) for r in use),
        }
        summaries.append(stats)
        sources = (("unified_new_panel_anchor", after["anchor"]),("historical_base",before["baseline2"])) if main else (("historical_base",before["baseline2"]),)
        for panel_name,reference in sources:
            for metric in ("overall",*METRICS):
                comparisons.append({"group":group,"reference":panel_name,"metric":metric,
                                    **paired(scores,reference,metric)})
        for ident in sorted(scores):
            value=scores[ident]
            detailed.append({"group":group,"sample_id":ident,"topic":raw[ident]["topic"],
                             **value["metrics"],"Overall Score":value["overall"],"reason":value["reason"]})
    writecsv(report_dir/"ten_groups.csv",summaries)
    writecsv(report_dir/"paired_differences.csv",comparisons)
    writecsv(report_dir/"per_sample_scores.csv",detailed)
    writecsv(report_dir/"dimensions.csv",[{"group":s["group"],**{k:s[k] for k in METRICS}} for s in summaries])
    save(report_dir/"ten_groups.json",summaries)
    save(report_dir/"paired_differences.json",comparisons)
    candidates=[]
    for group in NEW:
        val = paired(after[group],after["anchor"])
        correct = paired(after[group],after["anchor"],"Correctness")
        if acceptable(val,correct):
            candidates.append((val["delta"],group))
    preferred = sorted(candidates,key=lambda x:(-x[0],x[1]))[0][1] if candidates else "baseline2"
    recommendation = {"recommended":preferred,"rule":"positive paired 95% lower bound and practical improvement against same-panel base; Correctness guardrail",
                      "legacy_base_mean":float(np.mean([x["overall"] for x in before["baseline2"].values()])),
                      "same_panel_base_mean":float(np.mean([x["overall"] for x in after["anchor"].values()])),
                      "exp8_spec":lock["combination_spec"],"total_accounted_cny":spent()}
    save(report_dir/"selection.json",recommendation)
    plot(report_dir,summaries)
    print("RESULTS_READY",json.dumps(recommendation),flush=True)


def plot(directory, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Flash","Qwen3-8B","SFT","SFT+DPO","DPO+RAG","Thinking","Prompt","Base+RAG","Reflection","Exp8\n(base reused)"]
    colors = ["#ACA6AD","#638983","#A9A7B7","#B1979C","#8797A8","#899F91","#A8AA88","#B9A48F","#9E90A7","#B48D83"]
    means = [r["Overall Score"] for r in rows]
    yerr = [[m-r["Overall CI lower"] for m,r in zip(means,rows)],
            [r["Overall CI upper"]-m for m,r in zip(means,rows)]]
    fig,ax=plt.subplots(figsize=(13,5.3),layout="constrained")
    fig.patch.set_facecolor("#F8F6F2")
    ax.set_facecolor("#F8F6F2")
    bars=ax.bar(labels,means,color=colors,zorder=3,yerr=yerr,capsize=3,
                error_kw={"ecolor":"#4D5153","lw":1})
    for bar,mean,row in zip(bars,means,rows):
        ax.text(bar.get_x()+bar.get_width()/2,row["Overall CI upper"]+.045,f"{mean:.3f}",ha="center",fontsize=9)
    ax.set_ylim(0,5.46)
    ax.axvline(4.5,color="#B6ADB0",ls="--",lw=1,alpha=.65)
    ax.text(2,5.24,"Historical scoring batch",ha="center",fontsize=10,color="#5B555B")
    ax.text(7,5.24,"New batch · matched base 4.819",ha="center",fontsize=10,color="#5B555B")
    ax.set_ylabel("Overall score / 5")
    ax.set_title("Financial customer service | 371 CSConv dialogues")
    ax.grid(axis="y",alpha=.22,zorder=0)
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="x",labelsize=9)
    fig.savefig(directory/"overall_morandi.png",dpi=200)
    fig.savefig(directory/"overall_morandi.svg")
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["judge","select","freeze","report"])
    parser.add_argument("--phase",choices=["pilot","confirm","formal"])
    args=parser.parse_args()
    if args.action=="judge":
        if args.phase is None:parser.error("judge requires --phase")
        judge(args.phase)
    else:
        {"select":plan_combination,"freeze":freeze,"report":report}[args.action]()
