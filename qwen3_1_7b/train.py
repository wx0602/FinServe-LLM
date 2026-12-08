import os,argparse,json,time
from common import *

SFT_CHECKPOINT_STEPS=100

def sft_checkpoint_arguments():
 return dict(save_strategy="steps",save_steps=SFT_CHECKPOINT_STEPS,save_total_limit=1,save_only_model=False)

def existing_sft_checkpoint(output_dir,world_size):
 paths=sorted(
  (p for p in Path(output_dir).glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()),
  key=lambda p:int(p.name.split("-")[-1]),reverse=True
 )
 required=["adapter_config.json","adapter_model.safetensors","optimizer.pt","scheduler.pt","trainer_state.json"]
 required+=["rng_state.pth"] if world_size==1 else [f"rng_state_{i}.pth" for i in range(world_size)]
 for path in paths:
  if not all((path/name).is_file() and (path/name).stat().st_size for name in required):
   continue
  try:
   state=readj(path/"trainer_state.json")
   if state["global_step"]==int(path.name.split("-")[-1]):
    return str(path)
  except (OSError,ValueError,KeyError):
   continue
 if paths:
  raise RuntimeError(f"No complete SFT checkpoint found in {output_dir}; incomplete files have been kept.")
 return None
def encode_dialogue(row,tok,limit=2048):
 # Explicit non-thinking template; offsets ensure only response bodies and EOS contribute.
 header="<|im_start|>system\n"+SYSTEM+"<|im_end|>\n"
 def render(items):
  text=header;spans=[]
  for m in items:
   text+="<|im_start|>"+m["role"]+"\n"
   if m["role"]=="assistant":
    text+="<think>\n\n</think>\n\n";start=len(text);text+=m["content"]+"<|im_end|>";spans.append((start,len(text)));text+="\n"
   else:text+=m["content"]+"<|im_end|>\n"
  enc=tok(text,return_offsets_mapping=True,add_special_tokens=False)
  labels=[ident if any(a<=s and e<=b and e>s for a,b in spans) else -100 for ident,(s,e) in zip(enc["input_ids"],enc.pop("offset_mapping"))]
  return {"input_ids":enc["input_ids"],"attention_mask":enc["attention_mask"],"labels":labels}
 # Keep customer+reply units intact. Long conversations become non-overlapping windows.
 units=[];unit=[]
 for m in row["messages"]:
  if m["role"]=="user" and unit:units.append(unit);unit=[]
  unit.append(m)
 if unit:units.append(unit)
 windows=[];current=[]
 for unit in units:
  candidate=render(current+unit)
  if len(candidate["input_ids"])>limit and current:
   windows.append(render(current));current=[]
  current+=unit
 if current:windows.append(render(current))
 result=[]
 for x in windows:
  if len(x["input_ids"])>limit:
   # Pathological individual turn: preserve the rightmost context and response tokens.
   x={k:v[-limit:] for k,v in x.items()}
  if any(i!=-100 for i in x["labels"]):result.append(x)
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument("stage",choices=["sft","dpo"]);p.add_argument("--smoke",action="store_true");a=p.parse_args()
 import torch
 from datasets import Dataset
 from transformers import Trainer,TrainingArguments,TrainerCallback
 from peft import LoraConfig,get_peft_model
 seed();tok=tokenizer();tok.pad_token=tok.eos_token
 name=a.stage+("_smoke" if a.smoke else "")
 out=ROOT/"adapters"/name
 formal=not a.smoke
 formal_sft=a.stage=="sft" and formal
 world_size=int(os.getenv("WORLD_SIZE","1"))
 if world_size != 1:raise ValueError("Expected one visible training process")
 microbatch=2
 accumulation=16//(world_size*microbatch)
 resume=existing_sft_checkpoint(ROOT/f"outputs/{name}",world_size) if formal else None
 if resume and int(os.getenv("RANK","0"))==0:print("RESUMING_TRAINING",resume,flush=True)
 save_options=sft_checkpoint_arguments() if formal_sft else ({"save_strategy":"steps","save_steps":5,"save_total_limit":1,"save_only_model":False} if formal else {"save_strategy":"no"})
 config={"stage":a.stage,"smoke":a.smoke,"base_model":MODEL,"seed":SEED,"precision":"bf16","quantization":None,"lora_rank":16,"lora_alpha":32,"lora_dropout":.05,"max_length":2048,"batch_per_device":microbatch,"gradient_accumulation_steps":accumulation,"effective_batch":16,"resumed_from":resume,"epochs":2 if a.stage=="sft" else 1,"learning_rate":1e-4 if a.stage=="sft" else 5e-6,**save_options,"thinking":False,"world_size":world_size}
 microstep_cooldown_s=.35
 if int(os.getenv("RANK","0"))==0:
  config["microstep_cooldown_s"]=microstep_cooldown_s
  writej(ROOT/f"configs/{name}.json",config)
 class Log(TrainerCallback):
  def on_substep_end(self,args,state,control,**kwargs):
   torch.cuda.synchronize()
   time.sleep(microstep_cooldown_s)
   return control
  def on_step_end(self,args,state,control,**kwargs):
   torch.cuda.synchronize()
   time.sleep(microstep_cooldown_s)
   if formal_sft and state.global_step%SFT_CHECKPOINT_STEPS:
    control.should_save=False
   return control
  def on_log(self,args,state,control,logs=None,**kw):
   if state.is_world_process_zero:append(ROOT/f"logs/{name}_metrics.jsonl",{"step":state.global_step,**(logs or {})})
 if a.stage=="sft":
  model=load_model(training=True)
  model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],task_type="CAUSAL_LM"))
  train=readl(ROOT/"processed/train.jsonl");val=readl(ROOT/"processed/val.jsonl")
  if a.smoke:
   train=sorted(train,key=lambda x:sum(len(m["content"]) for m in x["messages"]),reverse=True)[:16]
   val=sorted(val,key=lambda x:sum(len(m["content"]) for m in x["messages"]),reverse=True)[:4]
  train=Dataset.from_list([x for row in train for x in encode_dialogue(row,tok)])
  val=Dataset.from_list([x for row in val for x in encode_dialogue(row,tok)])
  def collate(rows):
   n=max(len(r["input_ids"]) for r in rows)
   return {k:torch.tensor([r[k]+[(-100 if k=="labels" else tok.pad_token_id if k=="input_ids" else 0)]*(n-len(r[k])) for r in rows]) for k in ("input_ids","attention_mask","labels")}
  args=TrainingArguments(output_dir=str(ROOT/f"outputs/{name}"),num_train_epochs=config["epochs"],max_steps=2 if a.smoke else -1,per_device_train_batch_size=microbatch,per_device_eval_batch_size=1,gradient_accumulation_steps=accumulation,learning_rate=1e-4,warmup_ratio=.05,lr_scheduler_type="cosine",bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},logging_steps=1 if a.smoke else 10,eval_strategy="epoch",report_to="none",seed=SEED,ddp_find_unused_parameters=False,dataloader_num_workers=0,optim="adamw_torch",prediction_loss_only=True,**save_options)
  trainer=Trainer(model=model,args=args,train_dataset=train,eval_dataset=val,data_collator=collate,callbacks=[Log()])
 else:
  from trl import DPOConfig,DPOTrainer
  sft_path=ROOT/("adapters/sft_smoke" if a.smoke else "adapters/sft")
  model=load_model(sft_path,training=True)
  # Two lightweight adapters, shared frozen base: reference must be SFT, not original base.
  model.load_adapter(str(sft_path),adapter_name="reference",is_trainable=False)
  model.set_adapter("default")
  rows=readl(ROOT/"processed/preferences_train.jsonl");val=readl(ROOT/"processed/preferences_val.jsonl")
  if a.smoke and (not rows or not val):
   # Structural smoke fixtures only; never included in formal DPO or reported as experimental preferences.
   def fixture(split):
    out=[]
    for d in readl(ROOT/f"processed/{split}.jsonl")[:8]:
     m=d["messages"];i=next((i for i in range(len(m)-1,0,-1) if m[i]["role"]=="assistant" and m[i-1]["role"]=="user"),None)
     if i is not None:out.append({"messages":m[:i],"chosen":m[i]["content"],"rejected":"无法回答。","structural_smoke_fixture":True})
    return out
   rows=fixture("train");val=fixture("val")
  if a.smoke:rows=rows[:8];val=val[:2]
  if not rows or not val:raise RuntimeError("DPO requires nonempty, screened training AND validation preference pairs. Generate and filter preferences first.")
  def format_row(x):
   prompt=tok.apply_chat_template([{"role":"system","content":SYSTEM}]+x["messages"],tokenize=False,add_generation_prompt=True,enable_thinking=False)
   # Restrict the common prefix equally for both responses.
   prompt=tok.decode(tok.encode(prompt,add_special_tokens=False)[-1536:],skip_special_tokens=False)
   return {"prompt":prompt,"chosen":x["chosen"]+"<|im_end|>","rejected":x["rejected"]+"<|im_end|>"}
  args=DPOConfig(output_dir=str(ROOT/f"outputs/{name}"),num_train_epochs=1,max_steps=2 if a.smoke else -1,per_device_train_batch_size=microbatch,per_device_eval_batch_size=1,gradient_accumulation_steps=accumulation,learning_rate=5e-6,beta=.1,max_length=2048,max_prompt_length=1536,max_completion_length=512,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},precompute_ref_log_probs=True,use_logits_to_keep=True,model_adapter_name="default",ref_adapter_name="reference",eval_strategy="epoch",logging_steps=1 if a.smoke else 5,report_to="none",seed=SEED,ddp_find_unused_parameters=False,remove_unused_columns=False,dataloader_num_workers=0,**save_options)
  trainer=DPOTrainer(model=model,args=args,train_dataset=Dataset.from_list([format_row(x) for x in rows]),eval_dataset=Dataset.from_list([format_row(x) for x in val]),processing_class=tok,callbacks=[Log()])
 if trainer.is_world_process_zero():writej(ROOT/f"configs/{name}_trainer_arguments.json",trainer.args.to_dict())
 start=time.time();trainer.train(resume_from_checkpoint=resume);metrics=trainer.evaluate()
 if trainer.is_world_process_zero():
  model.set_adapter("default")
  model.save_pretrained(str(out),selected_adapters=["default"],safe_serialization=True)
  writej(ROOT/f"outputs/{name}_summary.json",{"seconds":time.time()-start,"training_steps":trainer.state.global_step,"training_loss":next((x["train_loss"] for x in reversed(trainer.state.log_history) if "train_loss" in x),None),"metrics":metrics,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"training_samples":len(trainer.train_dataset),"validation_samples":len(trainer.eval_dataset),"adapter":str(out)})
  print("FINAL_ADAPTER_SAVED",str(out),flush=True)
if __name__=="__main__":main()
