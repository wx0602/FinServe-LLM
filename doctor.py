"""Read-only environment and dataset/model checks. No paid calls, no training."""
import sys,platform,hashlib,json
from common import *
def main():
 import importlib.metadata as md
 import torch
 tok=tokenizer()
 print("Python",sys.version,"platform",platform.platform())
 for name in ("torch","transformers","peft","trl","accelerate","datasets","sentence-transformers","faiss-cpu"):
  print(name,md.version(name))
 print("CUDA",torch.cuda.is_available(),"BF16",torch.cuda.is_bf16_supported(),"GPU count",torch.cuda.device_count())
 for i in range(torch.cuda.device_count()):print(i,torch.cuda.get_device_name(i),torch.cuda.mem_get_info(i))
 index=readj(Path(MODEL)/"model.safetensors.index.json")
 missing=[p for p in set(index["weight_map"].values()) if not (Path(MODEL)/p).is_file()]
 if missing:raise RuntimeError(f"Missing weights: {missing}")
 manifest=readj(PROJECT/"大语言模型课程大作业/manifest.json")
 for rel,meta in manifest["files"].items():
  path=PROJECT/"大语言模型课程大作业"/rel
  assert hashlib.sha256(path.read_bytes()).hexdigest()==meta["sha256"],path
 # Verify non-thinking generation prefix and SFT label masks on real RoleCS only.
 from train import encode_dialogue
 d=readj(DATA/"RoleCS.json")[0];row={"messages":msgs(d)};features=encode_dialogue(row,tok)
 assert features and all(len(x["input_ids"])<=2048 and len(x["input_ids"])==len(x["labels"]) for x in features)
 for x in features:
  visible=tok.decode([i for i in x["labels"] if i!=-100],skip_special_tokens=False)
  assert "<|im_start|>user" not in visible and "<|im_start|>system" not in visible
 sample=tok.apply_chat_template([{"role":"user","content":"你好"}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
 assert "<think>\n\n</think>" in sample
 print("DATA_MODEL_AND_MASK_CHECKS_PASSED")
if __name__=="__main__":main()
