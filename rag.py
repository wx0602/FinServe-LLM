import argparse
import numpy as np
from common import *
EMBEDDING="BAAI/bge-small-zh-v1.5"
def rag_directory(smoke=False):
 directory=ROOT/("rag/smoke" if smoke else "rag")
 directory.mkdir(parents=True,exist_ok=True)
 return directory
class Retriever:
 def __init__(self,smoke=False):
  import faiss
  from sentence_transformers import SentenceTransformer
  self.encoder=SentenceTransformer(EMBEDDING,device="cpu")
  directory=rag_directory(smoke)
  self.index=faiss.read_index(str(directory/"index.faiss"))
  self.cases=readl(directory/"cases.jsonl")
 def search(self,messages,k=3):
  query="\n".join(m["content"] for m in messages[-3:])
  v=self.encoder.encode(["为这个句子生成表示以用于检索相关文章："+query],normalize_embeddings=True).astype("float32")
  scores,indices=self.index.search(v,k);rows=[{**self.cases[int(i)],"similarity":float(s)} for s,i in zip(scores[0],indices[0]) if i>=0]
  return "\n\n".join(f"案例{j+1}：客户：{x['query']}\n历史客服回复：{x['answer']}" for j,x in enumerate(rows)),rows
def build(smoke=False):
 import faiss
 from sentence_transformers import SentenceTransformer
 rows=[];seen=set();directory=rag_directory(smoke)
 dialogues=readl(ROOT/"processed/train.jsonl")
 if smoke:
  first_by_topic={}
  for dialogue in dialogues:first_by_topic.setdefault(dialogue["topic"],dialogue)
  dialogues=list(first_by_topic.values())
 for d in dialogues:
  m=d["messages"]
  for i,t in enumerate(m):
   if i and t["role"]=="assistant" and m[i-1]["role"]=="user":
    query="\n".join(x["content"] for x in m[max(0,i-3):i]);answer=t["content"]
    fp=digest([query,answer])
    if fp in seen:continue
    seen.add(fp);rows.append({"id":f"{d['id']}_{i}","dialogue_id":d["id"],"topic":d["topic"],"query":query[-500:],"answer":answer[:500]})
 encoder=SentenceTransformer(EMBEDDING,device="cpu")
 vectors=encoder.encode([r["query"] for r in rows],batch_size=64,show_progress_bar=True,normalize_embeddings=True).astype("float32")
 index=faiss.IndexFlatIP(vectors.shape[1]);index.add(vectors)
 faiss.write_index(index,str(directory/"index.faiss"));writel(directory/"cases.jsonl",rows)
 writej(directory/"manifest.json",{"embedding_model":EMBEDDING,"cases":len(rows),"dimension":vectors.shape[1],"source":"RoleCS training split ONLY","k":3})
if __name__=="__main__":
 parser=argparse.ArgumentParser()
 parser.add_argument("--smoke",action="store_true")
 build(parser.parse_args().smoke)
