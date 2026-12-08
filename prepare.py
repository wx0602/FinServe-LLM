import json, random, re, collections
from common import *
def normal(s):return re.sub(r"\s+","",s)
def pairhashes(d):
 m=msgs(d)
 return {digest([normal(m[i-1]["content"]),normal(t["content"])]) for i,t in enumerate(m) if i and t["role"]=="assistant" and m[i-1]["role"]=="user" and len(normal(m[i-1]["content"])+normal(t["content"]))>=80}
def main():
 raw=readj(DATA/"RoleCS.json")
 # Test data are accessed ONLY to construct opaque contamination hashes.
 test=readj(DATA/"CSConv.json")
 blocked=set().union(*(pairhashes(x) for x in test))
 groups=collections.defaultdict(list);excluded=[]
 for i,d in enumerate(raw):
  ident=f"rolecs_{i:05d}"
  if pairhashes(d)&blocked:excluded.append(ident);continue
  groups[d["source"]].append({"id":ident,"topic":d["source"],"messages":msgs(d),"raw_index":i})
 rng=random.Random(SEED);train=[];val=[]
 for topic,rows in sorted(groups.items()):
  rng.shuffle(rows);n=max(1,round(len(rows)*.1));val.extend(rows[:n]);train.extend(rows[n:])
 for name,rows in [("train",train),("val",val)]:writel(ROOT/f"processed/{name}.jsonl",rows)
 # One fixed last eligible response per dialogue; reference remains evaluator-only.
 cases=[]
 for i,d in enumerate(test):
  choices=contexts(d,f"csconv_{i:04d}")
  if choices:cases.append(choices[-1])
 # Stratified deterministic prefixes permit a budget-limited 100-case subset.
 by=collections.defaultdict(list)
 for x in cases:by[x["topic"]].append(x)
 for v in by.values():rng.shuffle(v)
 order=[]
 while any(by.values()):
  for k in sorted(by):
   if by[k]:order.append(by[k].pop())
 writel(ROOT/"processed/eval_sealed.jsonl",order)
 writej(ROOT/"processed/data_audit.json",{"seed":SEED,"raw_train_dialogues":len(raw),"train":len(train),"validation":len(val),"cross_dataset_pair_overlap_excluded":excluded,"evaluation_dialogues":len(cases),"evaluation_rule":"last eligible customer-to-agent reply per CSConv dialogue; stratified round-robin order","sha256":{p.name:__import__("hashlib").sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.json")}})
 print(readj(ROOT/"processed/data_audit.json"))
if __name__=="__main__":main()
