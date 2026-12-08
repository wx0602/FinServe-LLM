"""Join the complete formal panel and report paired, dialogue-clustered statistics."""
from collections import Counter, defaultdict
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from common import METRICS, SEED, digest
from inference_optimizations.plan import CONFIG, LEGACY_ROOT, OUT, ROOT, indexed, readj, readl, save
from inference_optimizations.score import cases_for
from run_inference import GROUPS

LABELS = ("Baseline", "Exp1", "Exp2", "Exp3", "Exp5", "Exp6", "Exp7", "Exp8")
COLORS = ("#839193","#849A90","#72938F","#92A3AA","#BE9E8D","#A9AA85","#B6959D","#7D8BA4")
DIMENSIONS = ("Overall Score", *METRICS)
METHODS = ("Raw", "SFT", "SFT+DPO", "SFT+DPO+RAG", "Prompt", "RAG", "Reflection", "Validation-selected")

def csv_file(path, rows):
    if not rows:
        raise ValueError(f"No report data: {path}")
    temp = path.with_suffix(".csv.part")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temp.open("w",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def mean(rows, key):
    return float(np.mean([row[key] for row in rows]))

def score(row, dimension):
    return row["overall"] if dimension == "Overall Score" else row["metrics"][dimension]

def bootstrap(ids, dialogue_by_sample, values):
    """Sample whole dialogues, with the original mean over evaluation units."""
    by_dialogue = defaultdict(list)
    for ident, value in zip(ids, values):
        by_dialogue[dialogue_by_sample[ident]].append(value)
    blocks = sorted(by_dialogue)
    sums = np.array([sum(by_dialogue[block]) for block in blocks])
    sizes = np.array([len(by_dialogue[block]) for block in blocks])
    draws = np.random.default_rng(SEED).integers(0,len(blocks),(CONFIG["bootstrap_draws"],len(blocks)))
    results = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo,hi = np.quantile(results,[0.025,0.975])
    return float(lo), float(hi), len(blocks)

def joined():
    cases = indexed(cases_for("formal"))
    judged = indexed(readl(OUT / "formal" / "judge.jsonl"))
    if len(cases) != 371 or set(judged) != set(cases):
        raise ValueError("Expected a complete frozen 371-dialogue scored panel")
    records = {}
    for group in GROUPS:
        reply = indexed(readl(OUT / "formal" / (group + ".jsonl")))
        if set(reply) != set(cases):
            raise ValueError(f"Incomplete generated output: {group}")
        records[group] = {}
        for ident, case in cases.items():
            row = reply[ident]
            if row["dialogue_id"] != case["dialogue_id"] or row["context_hash"] != digest(case["history"]):
                raise ValueError(f"Context identity mismatch for {group} {ident}")
            vote = judged[ident]
            matches = [s for s in vote["scores"] if s["group"] == group]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate Judge result for {group} {ident}")
            grade, = matches
            meta = vote["judge"]
            cost = meta["total_api_cost_cny"]
            count = len(vote["candidate_mapping"])
            records[group][ident] = {**row, "reference":case["reference"], "metrics":grade["metrics"],
                "overall":grade["overall"], "judge_reason":grade["reason"], "judge":meta,
                "judge_fee_allocation_cny":0.0 if grade.get("reused_from") else cost / count,
                "judge_panel_api_cost_cny":cost, "judge_error_status":meta["error_status"]}
    return cases, records

def training_rows():
    result = []
    attempts = readl(ROOT / "logs" / "training_attempts.jsonl")
    for stage in ("sft","dpo"):
        summary = readj(ROOT / f"outputs/{stage}_summary.json")
        usage = readj(ROOT / f"outputs/{stage}_usage.json")
        rows = [x for x in attempts if x["phase"] == stage]
        result.append({"model":"Qwen2.5-7B-Instruct", "stage":stage, "training_steps":summary["training_steps"],
                       "train_loss":summary["training_loss"], "eval_loss":summary["metrics"]["eval_loss"],
                       "peak_allocated_gib":summary["peak_allocated_gib"],
                       "last_attempt_seconds":usage["process_seconds"],
                       "total_attempt_gpu_hours":sum(x["gpu_hours"] for x in rows),
                       "gpu_hours_definition":"Allocated GPU wall hours including resumed attempts",
                       "train_examples":summary["training_samples"],"val_examples":summary["validation_samples"]})
        previous = readj(LEGACY_ROOT / f"outputs/{stage}_summary.json")
        old_logs = readl(LEGACY_ROOT / f"logs/{stage}_metrics.jsonl")
        result.append({"model":"Qwen3-8B", "stage":stage,
                       "training_steps":max((r["step"] for r in old_logs), default=None),
                       "train_loss":next((r["train_loss"] for r in reversed(old_logs) if "train_loss" in r),None),
                       "eval_loss":previous["metrics"]["eval_loss"],"peak_allocated_gib":previous["peak_allocated_gib"],
                       "last_attempt_seconds":previous["seconds"],
                       "total_attempt_gpu_hours":previous["seconds"]/3600 if stage=="dpo" else None,
                       "gpu_hours_definition":"Historical trainer interval" if stage=="dpo" else "Historical resume segment only. Full GPU hours unavailable.",
                       "train_examples":previous["training_samples"],"val_examples":previous["validation_samples"]})
    previous = LEGACY_ROOT/"qwen3_1_7b/inference_optimizations/outputs/results/training_cost.csv"
    with previous.open(encoding="utf-8-sig") as fp:
        result.extend(r for r in csv.DictReader(fp) if r["model"]=="Qwen3-1.7B")
    return result

def plots(directory, rows, differences, distribution):
    fg, bg = "#3F4749", "#F8F6F1"
    plt.rcParams.update({"figure.facecolor":bg,"axes.facecolor":bg,"font.family":"DejaVu Sans",
                         "axes.labelcolor":fg,"xtick.color":fg,"ytick.color":fg,"text.color":fg,
                         "axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":240})
    idx = np.arange(len(rows))
    means = [r["Overall Score"] for r in rows]
    fig,ax = plt.subplots(figsize=(10,4.6),layout="constrained")
    ax.bar(idx,means,color=COLORS,width=.7)
    ax.errorbar(idx,means,yerr=[[r["Overall Score"]-r["overall_lo95"] for r in rows],
                              [r["overall_hi95"]-r["Overall Score"] for r in rows]],fmt="none",ecolor=fg,capsize=3)
    ax.set(xticks=idx,xticklabels=LABELS,ylim=(0,5.28),ylabel="Mean overall score",title="Qwen2.5-7B-Instruct | CSConv")
    for i,m in enumerate(means):
        ax.text(i,m-.35,f"{m:.3f}",ha="center",fontsize=8)
    fig.savefig(directory/"overall_morandi.png")
    plt.close(fig)

    overall = [r for r in differences if r["dimension"] == "Overall Score"]
    fig,ax = plt.subplots(figsize=(8,4.8),layout="constrained")
    ax.axvline(0,color="#827E79",lw=1)
    for i,r in enumerate(overall):
        ax.errorbar(r["delta"],i,xerr=[[r["delta"]-r["lo95"]],[r["hi95"]-r["delta"]]],
                    fmt="o",color=COLORS[i+1],capsize=3)
    ax.set(yticks=range(len(overall)),yticklabels=LABELS[1:],xlabel="Paired change from Baseline (dialogue bootstrap 95% CI)")
    ax.invert_yaxis()
    fig.savefig(directory/"paired_morandi.png")
    plt.close(fig)

    values = [[r[n] for n in METRICS] for r in rows]
    cmap = LinearSegmentedColormap.from_list("customer_service",["#EEE6DD","#C9B7AD","#9DAFA9","#7B9698"])
    fig,ax = plt.subplots(figsize=(10,5),layout="constrained")
    image = ax.imshow(values,vmin=1,vmax=5,aspect="auto",cmap=cmap)
    for i,row in enumerate(values):
        for j,value in enumerate(row):
            ax.text(j,i,f"{value:.3f}",ha="center",va="center",color="#272E30")
    ax.set(yticks=idx,yticklabels=LABELS,xticks=range(len(METRICS)),xticklabels=METRICS)
    ax.tick_params(axis="x",labelrotation=15)
    fig.colorbar(image,ax=ax,shrink=.7)
    fig.savefig(directory/"dimensions_morandi.png")
    plt.close(fig)

    bins = sorted({r["overall_score"] for r in distribution})
    fig,axes = plt.subplots(3,3,figsize=(11,7),sharex=True,sharey=True,layout="constrained")
    for group,label,ax,color in zip(GROUPS,LABELS,axes.flat,COLORS):
        selected = {r["overall_score"]:r["fraction"] for r in distribution if r["group"]==group}
        ax.bar(bins,[selected[x] for x in bins],width=.16,color=color)
        ax.set_title(label)
        ax.set_xticks([1,2,3,4,5])
    axes.flat[-1].axis("off")
    fig.supxlabel("Overall score")
    fig.supylabel("Fraction of 371 samples")
    fig.savefig(directory/"distribution_morandi.png")
    plt.close(fig)

    fig,axes = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for i,stage in enumerate(("sft","dpo")):
        logs = readl(ROOT/f"logs/{stage}_metrics.jsonl")
        if steps := {r["step"]:r["loss"] for r in logs if "loss" in r}:
            ordered = sorted(steps)
            axes[i].plot(ordered,[steps[x] for x in ordered],color=COLORS[i+1],lw=1.5)
        axes[i].set(title=stage.upper(),xlabel="Optimizer step",ylabel="Training loss")
    fig.savefig(directory/"training_loss_morandi.png")
    plt.close(fig)

def plot_cross_size(directory, comparison):
    names = ("Qwen2.5", "1.7B", "8B")
    colors = ("#879D98","#A48D9E","#BFA18E")
    offsets = (-.25, 0, .25)
    labels = ["Base" if r["group"]=="baseline" else r["group"].capitalize() for r in comparison]
    fig, ax = plt.subplots(figsize=(10.2,4.8),layout="constrained")
    ax.axhline(0,color="#726E69",linewidth=1)
    for name, color, offset in zip(names,colors,offsets):
        values = [(i, r[name+" within-panel delta"]) for i,r in enumerate(comparison)
                  if r[name+" within-panel delta"] is not None]
        ax.bar([i+offset for i,v in values],[v for i,v in values],width=.23,label=name,color=color)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel="Change from the same-panel baseline",
           title="Within-panel changes across three Qwen models")
    ax.legend(frameon=False,ncol=3)
    ax.text(.01,.97,"Exp4 unavailable for Qwen2.5",transform=ax.transAxes,va="top",fontsize=8)
    fig.savefig(directory/"cross_size_deltas_morandi.png")
    plt.close(fig)

def main():
    cases, records = joined()
    out = OUT / "results"
    out.mkdir(parents=True,exist_ok=True)
    ids = list(cases)
    dialogue_by_sample = {k:v["dialogue_id"] for k,v in cases.items()}
    summary, paired, distributions, costs = [], [], [], []
    base = records["baseline"]
    for group,label,method in zip(GROUPS,LABELS,METHODS):
        rows = list(records[group].values())
        path = out / (group + "_samples.jsonl")
        part = path.with_suffix(".jsonl.part")
        with part.open("w",encoding="utf-8") as fp:
            for row in rows:
                fp.write(json.dumps(row,ensure_ascii=False)+"\n")
        part.replace(path)
        scores = [r["overall"] for r in rows]
        lo,hi,n = bootstrap(ids,dialogue_by_sample,scores)
        overall = float(np.mean(scores))
        row = {"group":group,"experiment":label,"method":method,"n":len(ids),"dialogues":n,
               "Overall Score":overall,"delta_from_baseline":overall-mean(list(base.values()),"overall"),
               "overall_lo95":lo,"overall_hi95":hi,"perfect_fraction":scores.count(5)/len(scores),
               "truncated":sum(r["truncated"] for r in rows),"reused_samples":sum("reused_from" in r for r in rows)}
        row.update({metric:float(np.mean([r["metrics"][metric] for r in rows])) for metric in METRICS})
        summary.append(row)
        costs.append({"model":"Qwen2.5-7B-Instruct","group":group,"n":len(rows),
                      "mean_generation_s":mean(rows,"latency_s"),"mean_total_latency_s":mean(rows,"wall_latency_s"),
                      "mean_retrieval_s":mean(rows,"retrieval_s"),"mean_token_pacing_s":mean(rows,"paced_s"),
                      "mean_input_tokens":mean(rows,"prompt_tokens"),"mean_output_tokens":mean(rows,"completion_tokens"),
                      "mean_thinking_tokens":mean(rows,"reasoning_tokens"),"mean_model_calls":mean(rows,"model_calls"),
                      "actual_model_calls":sum(r.get("new_model_calls",r["model_calls"]) for r in rows),
                      "allocated_judging_fee_cny":sum(r["judge_fee_allocation_cny"] for r in rows),
                      "latency_protocol":"Same GPU and pacing across 1.7B groups. Reused rows carry source latency."})
        counts = Counter(scores)
        for i in range(5,26):
            value = i/5
            distributions.append({"group":group,"overall_score":value,"count":counts[value],"fraction":counts[value]/len(scores)})
        if group != "baseline":
            for dimension in DIMENSIONS:
                sample_diffs = [score(records[group][id],dimension)-score(base[id],dimension) for id in ids]
                lower,upper,n = bootstrap(ids,dialogue_by_sample,sample_diffs)
                paired.append({"group":group,"dimension":dimension,"dialogues":n,
                               "delta":float(np.mean(sample_diffs)),"lo95":lower,"hi95":upper})
    archives = LEGACY_ROOT / "inference_optimizations" / "outputs"
    previous = LEGACY_ROOT / "qwen3_1_7b" / "inference_optimizations" / "outputs" / "results"
    archived = {r["group"]:r for r in readj(archives / "results" / "ten_groups.json")}
    early_base = archived["baseline2"]
    anchor = {}
    anchor_rows = readl(archives / "formal" / "judge.jsonl")
    for row in anchor_rows:
        for grade in row["scores"]:
            if grade["group"] == "anchor":
                anchor[row["id"]] = grade
    if set(anchor) != set(ids) or any(readj(ROOT/"configs/judge_lock.json").get(k) is None for k in ("revision", "system_fingerprint")):
        raise ValueError("Missing historical 8B raw baseline scores or current Judge identity")
    late_base = {dim:float(np.mean([score(g,dim) for g in anchor.values()])) for dim in DIMENSIONS}
    paired_old = readj(archives / "results" / "paired_differences.json")
    historic_ci = {r["group"]:r for r in paired_old if r["metric"] == "overall"
                   and r["reference"] == ("historical_base" if r["group"] in ("exp1","exp2","exp3")
                                          else "unified_new_panel_anchor")}
    with (previous / "summary.csv").open(encoding="utf-8-sig") as fp:
        prev_summary = {r["group"]:r for r in csv.DictReader(fp)}
    with (previous / "paired_differences.csv").open(encoding="utf-8-sig") as fp:
        prev_ci = {r["group"]:r for r in csv.DictReader(fp) if r["dimension"]=="Overall Score"}
    with (previous / "inference_cost.csv").open(encoding="utf-8-sig") as fp:
        costs.extend(r for r in csv.DictReader(fp) if r["model"]=="Qwen3-1.7B")
    current = {r["group"]:r for r in summary}
    current_ci = {r["group"]:r for r in paired if r["dimension"]=="Overall Score"}
    comparison = []
    methods = dict(zip(GROUPS, METHODS))
    for group in ("baseline","exp1","exp2","exp3","exp4","exp5","exp6","exp7","exp8"):
        row = current.get(group)
        old = archived["baseline2" if group=="baseline" else group]
        outcome = late_base if group == "baseline" else old
        base = early_base if group in ("exp1","exp2","exp3") else late_base
        score_17 = prev_summary[group]
        delta_old = float(outcome["Overall Score"])-float(base["Overall Score"])
        delta_17 = float(score_17["delta_from_baseline"])
        entry = {
            "group":group,"method":"Thinking" if group=="exp4" else methods[group],
            "Qwen2.5 status":"N/A" if row is None else "Completed",
            "Qwen2.5 score":row["Overall Score"] if row else None,
            "Qwen2.5 within-panel delta":row["delta_from_baseline"] if row else None,
            "1.7B score":score_17["Overall Score"],"1.7B within-panel delta":delta_17,
            "8B score":outcome["Overall Score"],"8B within-panel delta":delta_old,
            "8B baseline used":base["Overall Score"],
            "8B panel":"Earlier five-group" if group in ("exp1","exp2","exp3") else "Later inference-only panel",
            "8B historical baseline score":early_base["Overall Score"],
            "8B later baseline score":late_base["Overall Score"],
            "batch_note":"Different Judge batches and model configurations; differences are descriptive.",
            "method_note":"Exp8 selections are model-specific." if group=="exp8" else "",
        }
        for key, intervals in (("Qwen2.5",current_ci),("1.7B",prev_ci),("8B",historic_ci)):
            if group != "baseline" and group in intervals:
                entry[key+" paired lo95"] = intervals[group]["lo95"]
                entry[key+" paired hi95"] = intervals[group]["hi95"]
        for dim in METRICS:
            entry["Qwen2.5 "+dim] = row[dim] if row else None
            entry["1.7B "+dim] = score_17[dim]
            entry["8B "+dim] = outcome[dim]
        comparison.append(entry)
        if group=="baseline":
            old = {**old,"latency_protocol":"Historical original baseline generation; replies were reused in the later panel."}
        costs.append({"model":"Qwen3-8B","group":group,"n":old["n"],
                      "mean_generation_s":old["mean_generation_s"],"mean_total_latency_s":old["mean_total_latency_s"],
                      "mean_input_tokens":old["mean_prompt_tokens"],"mean_output_tokens":old["mean_completion_tokens"],
                      "mean_thinking_tokens":old["mean_reasoning_tokens"],
                      "latency_protocol":old.get("latency_protocol","Historical hardware, pacing and batch may differ.")})
    formal = readj(ROOT / "inference_optimizations/configs/formal_lock.json")
    best = max(summary,key=lambda row:row["Overall Score"])
    reliable = [p for p in paired if p["dimension"]=="Overall Score" and p["lo95"]>0]
    supported = {p["group"] for p in reliable}
    chosen = max((row for row in summary if row["group"] in supported),
                 key=lambda row:row["Overall Score"], default=summary[0])
    inference = {"top_observed_group":best["group"],"top_observed_score":best["Overall Score"],
                 "candidate_for_followup":chosen["group"],
                 "selection_basis":"Largest observed score with a positive paired interval. Intervals are pointwise.",
                 "positive_paired_ci_groups":[p["group"] for p in reliable],
                 "exp8_selection":formal["selection"],"exp8_confirmation":formal["confirmation"],
                 "bootstrap":{"unit":"dialogue_id","iterations":CONFIG["bootstrap_draws"],"seed":SEED},
                 "cross_size_interpretation":"The two 8B panels and the 1.7B and Qwen2.5 panels are reported descriptively. Architecture, training data and original post-training strategies may differ."}
    save(out/"analysis.json",inference)
    for name, rows in (("summary",summary),("paired_differences",paired),("distributions",distributions),
                       ("inference_cost",costs),("training_cost",training_rows()),("cross_size",comparison),
                       ("dimensions",[{"group":s["group"],**{dim:s[dim] for dim in DIMENSIONS}} for s in summary])):
        csv_file(out/(name+".csv"),rows)
    csv_file(out/"experiment_matrix.csv",
             [{"group":g,"method":"Thinking" if g=="exp4" else methods[g],
               "status":"N/A" if g=="exp4" else "Completed"}
              for g in ("baseline","exp1","exp2","exp3","exp4","exp5","exp6","exp7","exp8")])
    plots(out,summary,paired,distributions)
    plot_cross_size(out,comparison)
    print("REPORT_COMPLETE", out, flush=True)

if __name__ == "__main__":
    main()
