import os, json, time, random, hashlib, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
DATA=Path(os.environ.get("FINANCE_DATA_DIR",str(ROOT.parent/"data")))
MODEL=os.environ.get("FINANCE_BASE_MODEL",str(ROOT.parent/"models"/"Qwen3-1.7B"))
SEED=42
SYSTEM="你是中文金融服务平台的专业客服。结合对话历史直接、准确地回答当前问题，记住用户已提供的信息和诉求变化。区分业务咨询与办理，办理前确认意愿。没有查询或操作结果时，不得编造账户信息、业务规则或声称已经办理成功；信息不足时说明限制并给出下一步。不要要求用户在聊天中提供完整身份证号、密码或验证码。"
METRICS=["Correctness","Relevance","Completeness","Context Understanding","Service Quality"]
for name in ("configs","logs","outputs","adapters","processed","rag","figures"):
 (ROOT/name).mkdir(exist_ok=True)
def readj(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def writej(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding="utf-8")
def readl(p):
 p=Path(p)
 return [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines() if s.strip()] if p.exists() else []
def writel(p,rows):
 with Path(p).open("w",encoding="utf-8") as f:
  for x in rows:f.write(json.dumps(x,ensure_ascii=False)+"\n")
def append(p,x):
 with Path(p).open("a",encoding="utf-8") as f:f.write(json.dumps(x,ensure_ascii=False)+"\n")
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def seed():
 random.seed(SEED)
 import numpy as np,torch
 np.random.seed(SEED);torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
def msgs(d):return [{"role":"assistant" if t["speaker"]=="客服" else "user","content":t["text"].strip()} for t in d["dialogue"]]
def contexts(d,ident):
 m=msgs(d)
 return [{"id":f"{ident}_{i}","dialogue_id":ident,"topic":d["source"],"messages":m[:i],"reference":t["content"]} for i,t in enumerate(m) if i and t["role"]=="assistant" and m[i-1]["role"]=="user"]
def tokenizer():
 from transformers import AutoTokenizer
 return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
def load_model(adapter=None,training=False):
 import torch
 from transformers import AutoModelForCausalLM
 from peft import PeftModel
 rank=int(os.environ.get("LOCAL_RANK","0"))
 model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,attn_implementation="sdpa",device_map={"":rank},local_files_only=True)
 if adapter:model=PeftModel.from_pretrained(model,str(adapter),is_trainable=training)
 model.config.use_cache=not training
 return model
def truncate_history(messages,tok,limit=4096):
 m=list(messages)
 while len(m)>1 and len(tok.apply_chat_template([{"role":"system","content":SYSTEM}]+m,tokenize=True,add_generation_prompt=True,enable_thinking=False))>limit:
  m=m[1:]
  while len(m)>1 and m[0]["role"]!="user":m=m[1:]
 return m
def generate(model,tok,messages,rag_context=None,sample=False):
 import torch
 m=truncate_history(messages,tok)
 system=SYSTEM
 if rag_context:
  rag_context=tok.decode(tok.encode(rag_context,add_special_tokens=False)[:1536],skip_special_tokens=True)
  system+="\n以下为其他客户的历史案例，仅供服务策略参考，不是当前客户的账户事实，也不是权威业务规则。不要照搬其中的办理结果、数字或个人信息。\n"+rag_context
 rendered=tok.apply_chat_template([{"role":"system","content":system}]+m,tokenize=False,add_generation_prompt=True,enable_thinking=False)
 inputs=tok(rendered,return_tensors="pt",add_special_tokens=False).to(next(model.parameters()).device)
 kwargs={"max_new_tokens":512,"do_sample":sample,"pad_token_id":tok.eos_token_id}
 if sample:kwargs.update(temperature=.7,top_p=.9)
 torch.cuda.synchronize();start=time.perf_counter()
 with torch.inference_mode():outputs=model.generate(**inputs,**kwargs)
 torch.cuda.synchronize();elapsed=time.perf_counter()-start
 ids=outputs[0,inputs["input_ids"].shape[1]:];text=tok.decode(ids,skip_special_tokens=True)
 return {"response":text,"latency_s":elapsed,"prompt_tokens":inputs["input_ids"].shape[1],"completion_tokens":len(ids),"truncated":bool(len(ids)==512 and int(ids[-1])!=tok.eos_token_id)}
