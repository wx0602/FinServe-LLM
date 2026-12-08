"""Unified Python inference interface. No web server or frontend."""
import time
from common import *
class CustomerServiceModel:
 def __init__(self,group="exp3"):
  if group not in ("baseline1","baseline2","exp1","exp2","exp3"):raise ValueError(group)
  self.group=group;self.tok=tokenizer();self.api=None;self.model=None;self.retriever=None
  if group=="baseline1":
   from api_client import BudgetAPI
   self.api=BudgetAPI()
  else:
   adapter={"baseline2":None,"exp1":ROOT/"adapters/sft","exp2":ROOT/"adapters/dpo","exp3":ROOT/"adapters/dpo"}[group]
   self.model=load_model(adapter);self.model.eval()
   if group=="exp3":
    from rag import Retriever
    self.retriever=Retriever()
 def reply(self,messages):
  if not messages or messages[-1]["role"]!="user":raise ValueError("messages must end with a user question")
  history=truncate_history(messages,self.tok)
  if self.api:return self.api.call(self.api.cfg["baseline_model"],[{"role":"system","content":SYSTEM}]+history,purpose="interactive")
  start=time.perf_counter();context=None;cases=[]
  if self.retriever:context,cases=self.retriever.search(history)
  retrieval_s=time.perf_counter()-start
  return {**generate(self.model,self.tok,history,context),"retrieval_s":retrieval_s,"retrieved_cases":cases}
