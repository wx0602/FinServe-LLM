import csv
import numpy as np
from common import *
def csvwrite(path,rows):
 if not rows:return
 with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 import matplotlib
 matplotlib.use("Agg")
 import matplotlib.pyplot as plt
 judged=readl(ROOT/"outputs/judge.jsonl")
 if not judged:raise RuntimeError("No actual judge results; no result table will be fabricated.")
 groups=["baseline1","baseline2","exp1","exp2","exp3"];values={g:[] for g in groups};flat=[]
 for row in judged:
  for s in row["scores"]:
   values[s["group"]].append(s["overall"]);flat.append({"id":row["id"],"topic":row["topic"],"group":s["group"],**s["metrics"],"Overall Score":s["overall"],"reason":s["reason"]})
 csvwrite(ROOT/"outputs/per_sample_scores.csv",flat)
 rng=np.random.default_rng(SEED);n=len(judged);indices=rng.integers(0,n,(5000,n));summary=[]
 for g in groups:
  a=np.array(values[g]);boot=a[indices].mean(1);raw={x["id"]:x for x in readl(ROOT/f"outputs/{g}.jsonl")};matched=[raw[x["id"]] for x in judged]
  row={"group":g,"n":n,**{k:float(np.mean([r[k] for r in flat if r["group"]==g])) for k in METRICS},"Overall Score":float(a.mean()),"overall_ci_low":float(np.quantile(boot,.025)),"overall_ci_high":float(np.quantile(boot,.975)),"mean_generation_seconds":float(np.mean([x["latency_s"] for x in matched])),"mean_retrieval_seconds":float(np.mean([x.get("retrieval_s",0) for x in matched])),"mean_input_tokens":float(np.mean([x["prompt_tokens"] for x in matched])),"mean_output_tokens":float(np.mean([x["completion_tokens"] for x in matched])),"truncated_responses":sum(x.get("truncated",False) for x in matched)}
  summary.append(row)
 csvwrite(ROOT/"outputs/comparison.csv",summary);writej(ROOT/"outputs/comparison.json",summary)
 pairs=[]
 for g in ("exp1","exp2","exp3"):
  ref={"exp1":"baseline2","exp2":"exp1","exp3":"exp2"}[g];delta=np.array(values[g])-np.array(values[ref]);b=delta[indices].mean(1)
  pairs.append({"comparison":g+" minus "+ref,"mean_difference":float(delta.mean()),"ci_low":float(np.quantile(b,.025)),"ci_high":float(np.quantile(b,.975))})
 csvwrite(ROOT/"outputs/paired_differences.csv",pairs)
 topics=[]
 for topic in sorted({x["topic"] for x in flat}):
  for g in groups:
   rs=[x for x in flat if x["topic"]==topic and x["group"]==g]
   topics.append({"topic":topic,"group":g,"n":len(rs),"overall":float(np.mean([x["Overall Score"] for x in rs]))})
 csvwrite(ROOT/"outputs/by_topic.csv",topics)
 plt.figure(figsize=(8,4));means=[r["Overall Score"] for r in summary]
 plt.bar(groups,means);plt.errorbar(groups,means,yerr=[[r["Overall Score"]-r["overall_ci_low"] for r in summary],[r["overall_ci_high"]-r["Overall Score"] for r in summary]],fmt="none",c="black",capsize=4);plt.ylim(1,5);plt.ylabel("Judge overall score (95% CI)");plt.tight_layout();plt.savefig(ROOT/"figures/overall_scores.png",dpi=180);plt.close()
 fig,ax=plt.subplots(figsize=(10,4))
 for g in groups:
  ax.plot(range(len(METRICS)),[next(r for r in summary if r["group"]==g)[k] for k in METRICS],marker="o",label=g)
 ax.set_xticks(range(len(METRICS)),["Correctness","Relevance","Completeness","Context","Service"]);ax.set_ylim(1,5);ax.legend();fig.tight_layout();fig.savefig(ROOT/"figures/metric_comparison.png",dpi=180);plt.close(fig)
 for stage in ("sft","dpo"):
  logs=readl(ROOT/f"logs/{stage}_metrics.jsonl");train=[x for x in logs if "loss" in x];val=[x for x in logs if "eval_loss" in x]
  if not train:continue
  plt.figure(figsize=(7,4));plt.plot([x["step"] for x in train],[x["loss"] for x in train],label="train loss")
  if val:plt.plot([x["step"] for x in val],[x["eval_loss"] for x in val],marker="o",label="validation loss")
  plt.xlabel("Optimizer step");plt.ylabel("Loss");plt.legend();plt.tight_layout();plt.savefig(ROOT/f"figures/{stage}_loss.png",dpi=180);plt.close()
 costs=readl(ROOT/"logs/api_costs.jsonl");writej(ROOT/"outputs/api_cost_summary.json",{"charged_or_reserved_cny":sum(x["charged_or_reserved_cny"] for x in costs),"calls":sum(x.get("status")=="reserved" or not x.get("attempt_id") for x in costs),"note":"Estimated CNY usage plus any outstanding reservations. Early smoke tests charge conservative peak/cache-miss prices. Check provider billing for actual cost."})
 print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
