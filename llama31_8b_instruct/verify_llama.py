"""Check native templates and record a local training and generation smoke pass."""
import argparse
from pathlib import Path

from common import MODEL, ROOT, SYSTEM, readj, readl, tokenizer
from inference_optimizations.plan import OUT, save
from llama_chat import ASSISTANT_HEADER, END_OF_TURN, render_chat
from run_inference import GROUPS
from train import encode_dialogue, format_dpo_pair


def verify_templates():
    from trl import DPOTrainer
    tok = tokenizer()
    assert (tok.bos_token_id, tok.eos_token_id) == (128000, 128009)
    assert tok.convert_tokens_to_ids(END_OF_TURN) == tok.eos_token_id
    assert tok.eos_token_id in readj(Path(MODEL) / "generation_config.json")["eos_token_id"]
    for split in ("train", "val"):
        dialogs = readl(ROOT / f"processed/{split}.jsonl")
        for row in dialogs[:12]:
            hist = [{"role":"system", "content":SYSTEM}, *row["messages"]]
            expected = render_chat(tok,hist)
            encoded, = encode_dialogue(row,tok,32768)
            assert tok.decode(encoded["input_ids"],skip_special_tokens=False)==expected,row["id"]
            labels = [i for i in encoded["labels"] if i != -100]
            assert tok.decode(labels,skip_special_tokens=False)=="".join(
                m["content"].strip()+END_OF_TURN for m in hist if m["role"]=="assistant"), row["id"]
        pairs = readl(ROOT / f"processed/preferences_{split}.jsonl")
        for pair in pairs:
            formatted = format_dpo_pair(pair,tok)
            assert pair["messages"][-1]["role"]=="user"
            assert formatted["prompt"].endswith(ASSISTANT_HEADER)
            assert formatted["chosen"].strip() and formatted["rejected"].strip()
            assert formatted["chosen"] != formatted["rejected"]
            assert END_OF_TURN not in formatted["chosen"] and END_OF_TURN not in formatted["rejected"]
            tokenized = DPOTrainer.tokenize_row(formatted,tok,max_prompt_length=1536,
                                                max_completion_length=512,add_special_tokens=False)
            for key in ("chosen_input_ids","rejected_input_ids"):
                ids = tokenized[key]
                assert ids[-1] == tok.eos_token_id and ids.count(tok.eos_token_id)==1
        print("NATIVE_TEMPLATE_LOSS_MASK_AND_REAL_DPO_PAIRS_OK",split,len(dialogs),len(pairs),flush=True)


def verify_smoke():
    records = {}
    for stage in ("sft","dpo"):
        state=readj(ROOT/f"outputs/{stage}_smoke_summary.json")
        assert state["training_steps"]==2 and Path(state["adapter"],"adapter_model.safetensors").is_file()
        records[stage] = {"steps":state["training_steps"],"peak_allocated_gib":state["peak_allocated_gib"]}
    cases = set()
    for group in GROUPS:
        if group == "exp8":
            continue
        row, = readl(OUT/"smoke"/(group+".jsonl"))
        assert row["response"].strip() and not row.get("error_status"),group
        cases.add((row["sample_id"],row["context_hash"]))
    assert len(cases)==1
    save(ROOT/"configs/local_smoke_pass.json",{"training":records,"inference_groups":len(GROUPS)-1,"judge":"deferred"})
    print("LOCAL_SMOKE_APPROVED",records,len(GROUPS)-1,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("templates","outputs"))
    (verify_templates if parser.parse_args().stage=="templates" else verify_smoke)()
