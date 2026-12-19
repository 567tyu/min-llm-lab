#!/usr/bin/env python3
"""在书籍的“留出片段”（每本书最后 10% 的文本）上算困惑度 PPL，比较读书前后。
用法: python3 scripts/eval_ppl.py <adapter|none> <out.json>
"""
import sys, json, glob, random, math, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(2)
adapter, out_file = sys.argv[1], sys.argv[2]
MODEL = "out/base_qwen2.5-0.5b-instruct"
SEQ = 256
tok = AutoTokenizer.from_pretrained(MODEL)

cache = torch.load("books/token_cache.pt", weights_only=False)["books"] if __import__("os").path.exists("books/token_cache.pt") else None
if cache is None:
    raise SystemExit("token_cache missing: run train_lora.py once to build it")

rng = random.Random(0)
idxs = rng.sample(range(len(cache)), min(60, len(cache)))
chunks = []
for i in idxs:
    b = cache[i]
    tail = b[int(len(b) * 0.92):]
    if len(tail) >= SEQ:
        chunks.append(tail[-SEQ:].long())

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
if adapter != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

nlls = []
with torch.no_grad():
    for x in chunks:
        x = x.unsqueeze(0)
        logits = model(input_ids=x).logits[:, :-1].float()
        tgt = x[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        nlls.append(loss.item() / tgt.numel())
ppl = math.exp(sum(nlls) / len(nlls))
res = {"adapter": adapter, "chunks": len(chunks), "avg_nll": sum(nlls) / len(nlls), "ppl": ppl}
json.dump(res, open(out_file, "w"), ensure_ascii=False, indent=2)
print(json.dumps(res, ensure_ascii=False))