#!/usr/bin/env python3
"""跑评测集：对给定模型（base 或 base+LoRA adapter）逐题生成并保存答案。
用法: python3 scripts/eval_run.py <model_path> <adapter_path|none> <out.jsonl>
"""
import sys, json, time, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(2)
model_path, adapter, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 220

tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
if adapter != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

qs = json.load(open("eval/questions.json", encoding="utf-8"))
done = set()
if os.path.exists(out_file):
    for line in open(out_file, encoding="utf-8"):
        done.add(json.loads(line)["id"])

t0 = time.time()
with open(out_file, "a", encoding="utf-8") as f:
    for i, item in enumerate(qs):
        if item["id"] in done:
            continue
        msgs = [{"role": "user", "content": item["q"]}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        must = item.get("must_any", [])
        low = ans.lower()
        ok = all(any(k.lower() in low for k in grp) if isinstance(grp, list) else grp.lower() in low
                 for grp in [must]) if must else None
        rec = {"id": item["id"], "cat": item["cat"], "q": item["q"], "ans": ans, "auto_pass": bool(ok)}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"[{i+1}/{len(qs)}] {item['id']} pass={ok} ({time.time()-t0:.0f}s)", flush=True)
print("ALL DONE", out_file, f"{time.time()-t0:.0f}s")