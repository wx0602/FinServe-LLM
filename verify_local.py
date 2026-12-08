"""Offline critical-logic checks with isolated fixtures; never experimental results."""
import ast,json,pathlib,tempfile,re,time,types,os,uuid
from contextlib import nullcontext
ROOT_CODE=pathlib.Path(__file__).resolve().parent
def extracted(filename,names,env):
 tree=ast.parse((ROOT_CODE/filename).read_text(encoding="utf-8"))
 nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
 assert {n.name for n in nodes}==set(names)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),filename,"exec"),env)
 return env
def main():
 results=[]
 metrics=["Correctness","Relevance","Completeness","Context Understanding","Service Quality"]
 env=extracted("pipeline.py",["parse_scores"],{"json":json,"METRICS":metrics})
 valid={"scores":[{"candidate_id":"A","metrics":dict.fromkeys(metrics,4),"reason":"依据充分。"}]}
 assert env["parse_scores"](json.dumps(valid),["A"])[0]["overall"]==4
 for mutation in ("out_of_range","wrong_metric","missing_reason","wrong_id"):
  bad=json.loads(json.dumps(valid))
  if mutation=="out_of_range":bad["scores"][0]["metrics"]["Correctness"]=6
  elif mutation=="wrong_metric":bad["scores"][0]["metrics"].pop("Relevance")
  elif mutation=="missing_reason":bad["scores"][0]["reason"]=""
  else:bad["scores"][0]["candidate_id"]="B"
  try:env["parse_scores"](json.dumps(bad),["A"])
  except (ValueError,KeyError):pass
  else:raise AssertionError(mutation)
 results.append("judge_schema_and_bounds")
 class FakeTokenizer:
  def __call__(self,text,**kwargs):
   return {"input_ids":[ord(c) for c in text],"attention_mask":[1]*len(text),"offset_mapping":[(i,i+1) for i in range(len(text))]}
 env=extracted("train.py",["encode_dialogue"],{"SYSTEM":"测试客服"})
 messages=[]
 for i in range(6):
  messages.extend([{"role":"user","content":f"用户隐私{i}不能被当作训练答案。"},{"role":"assistant","content":f"客服目标{i}回答。"}])
 features=env["encode_dialogue"]({"messages":messages},FakeTokenizer(),limit=220)
 assert len(features)>1
 supervised="".join(chr(t) for x in features for t in x["labels"] if t!=-100)
 assert "用户隐私" not in supervised and "测试客服" not in supervised and "<think>" not in supervised
 assert all(f"客服目标{i}回答。" in supervised for i in range(6))
 assert all(len(x["input_ids"])<=220 and len(x["input_ids"])==len(x["labels"]) for x in features)
 results.append("assistant_loss_mask_and_dialogue_windows")
 with tempfile.TemporaryDirectory(prefix="finance_logic_checks_") as tmp:
  root=pathlib.Path(tmp);(root/"logs").mkdir()
  env={"Path":pathlib.Path,"ROOT":root,"json":json,"time":time,"uuid":uuid,"os":os,"is_safe_offpeak":lambda:False,"FileLock":lambda *a,**kw:nullcontext()}
  extracted("common.py",["readl","append"],env);extracted("api_client.py",["BudgetLimit","BudgetAPI"],env)
  class Provider:
   calls=0
   fail=False
   def create(self,**kwargs):
    self.calls+=1
    if self.fail:raise TimeoutError("test only")
    assert kwargs["extra_body"]=={"thinking":{"type":"disabled"}}
    return types.SimpleNamespace(id="fixture",model="fixture-model",usage=types.SimpleNamespace(model_dump=lambda:{"prompt_tokens":10,"completion_tokens":4}),choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="测试"),finish_reason="stop")])
  provider=Provider();api=env["BudgetAPI"].__new__(env["BudgetAPI"]);api.client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=provider))
  api.cfg={"stop_at_cny":8.5,"prices_cny_per_million":{"fixture":{"input_miss":None,"output":None}}}
  try:api.call("fixture",[{"role":"user","content":"测试"}])
  except RuntimeError:pass
  else:raise AssertionError("Missing prices accepted")
  assert provider.calls==0
  api.cfg["prices_cny_per_million"]["fixture"]={"input_miss":1e6,"output":1e6}
  try:api.call("fixture",[{"role":"user","content":"测试"}])
  except RuntimeError:pass
  else:raise AssertionError("Over-budget request sent")
  assert provider.calls==0
  api.cfg["prices_cny_per_million"]["fixture"]={"input_miss":.1,"output":.1}
  answer=api.call("fixture",[{"role":"user","content":"测试"}],max_tokens=20)
  assert answer["response"]=="测试" and provider.calls==1
  rows=env["readl"](root/"logs/api_costs.jsonl")
  assert rows[0]["status"]=="reserved"
  assert abs(sum(r["charged_or_reserved_cny"] for r in rows)-1.4e-6)<1e-12
  provider.fail=True
  try:api.call("fixture",[{"role":"user","content":"测试"}],max_tokens=20)
  except RuntimeError:pass
  else:raise AssertionError("Provider error swallowed")
  rows=env["readl"](root/"logs/api_costs.jsonl")
  assert len(rows)==4 and rows[-1]["status"]=="unknown_charge_error" and rows[-2]["charged_or_reserved_cny"]>0
  results.append("budget_missing_prices_and_preflight_ceiling")
  results.append("api_usage_accounting_and_error_reservation")
 for p in ROOT_CODE.glob("*.py"):compile(p.read_text(encoding="utf-8"),str(p),"exec")
 report={"offline_checks":results,"python_syntax_files":len(list(ROOT_CODE.glob("*.py"))),"status":"passed","gpu_training_verified":False,"paid_api_verified":False,"real_experimental_results":False}
 (ROOT_CODE/"VALIDATION.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
