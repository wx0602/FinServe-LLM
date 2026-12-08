"""Verify native Qwen2.5 templates, assistant labels and real DPO pair boundaries."""
import json
from pathlib import Path

from common import MODEL, ROOT, SYSTEM, readl, tokenizer
from train import encode_dialogue

tok = tokenizer()
assert tok.eos_token == "<|im_end|>" and tok.eos_token_id == 151645
cfg = json.loads((Path(MODEL)/"generation_config.json").read_text())
assert tok.eos_token_id in cfg["eos_token_id"]
for split in ("train", "val"):
    rows = readl(ROOT/f"processed/{split}.jsonl")
    for d in rows[:12]:
        history = d["messages"]
        chat = [{"role":"system", "content":SYSTEM}, *history]
        expected = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
        assert "<think>" not in expected and "</think>" not in expected
        items = encode_dialogue(d,tok,limit=32768)
        assert len(items)==1
        item, = items
        plain = tok.decode(item["input_ids"],skip_special_tokens=False)
        assert plain==expected,(split,d["id"])
        ids = [x for x in item["labels"] if x != -100]
        assert tok.decode(ids,skip_special_tokens=False) == "".join(
            m["content"]+tok.eos_token for m in history if m["role"]=="assistant"),d["id"]
    prefs = readl(ROOT/f"processed/preferences_{split}.jsonl")
    for pair in prefs:
        native = tok.apply_chat_template([{"role":"system","content":SYSTEM},*pair["messages"]],
                                         tokenize=False,add_generation_prompt=True)
        assert native.endswith("<|im_start|>assistant\n")
        assert pair["messages"][-1]["role"]=="user"
        assert isinstance(pair["chosen"],str) and isinstance(pair["rejected"],str)
        assert pair["chosen"].strip() and pair["rejected"].strip() and pair["chosen"] != pair["rejected"]
    print("TEMPLATE_LOSS_MASK_AND_DPO_PAIRS_OK",split,len(rows),len(prefs),flush=True)
