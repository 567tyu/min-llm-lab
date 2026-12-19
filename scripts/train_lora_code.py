#!/usr/bin/env python3
"""代码 SFT：LoRA 微调 Qwen2.5-Coder-0.5B-Instruct 写 Python 代码。
数据：iamtarun/python_code_instructions_18k_alpaca（18,612 条 instruction→Python 代码）
损失只算在 assistant 回答的 token 上（prompt 部分 mask 掉）。
"""
import os, sys, time, math, random, json
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

torch.set_num_threads(2)
SEED = 7; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

MODEL = os.environ.get("MODEL", "out/base_qwen2.5-coder-0.5b-instruct")
OUT = os.environ.get("OUT", "out/lora_code")
STEPS = int(os.environ.get("STEPS", "500"))
SEQ = int(os.environ.get("SEQ", "448"))
LR = float(os.environ.get("LR", "2e-4"))
LORA_R = int(os.environ.get("LORA_R", "32"))
LAYERS_FROM = int(os.environ.get("LAYERS_FROM", "16"))
WARMUP = int(os.environ.get("WARMUP", "25"))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "50"))
CACHE = os.environ.get("CACHE", "code_data/sft_cache.pt")

# ---------- 1. 构造 SFT 样本 ----------
if os.path.exists(CACHE):
    samples = torch.load(CACHE, weights_only=False)["samples"]
else:
    import pyarrow.parquet as pq
    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = pq.read_table("code_data/train.parquet").to_pylist()
    samples = []
    for r in rows:
        user = r["instruction"].strip()
        if r["input"] and r["input"].strip():
            user += "\n" + r["input"].strip()
        ans = r["output"].strip()
        if not ans:
            continue
        prompt = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=False)
        ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
        ids_a = tok(ans + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = torch.tensor(ids_p + ids_a, dtype=torch.int32)
        if len(ids) <= SEQ and len(ids) > 20:
            samples.append({"ids": ids, "prompt_len": len(ids_p)})
    torch.save({"samples": samples}, CACHE)
    print(f"SFT samples {len(samples)} / {len(rows)} (<= {SEQ} tokens)", flush=True)

print(f"samples {len(samples)}; steps={STEPS} seq<={SEQ} lr={LR} r={LORA_R} layers>={LAYERS_FROM}", flush=True)

# ---------- 2. 模型 ----------
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_R * 2, lora_dropout=0.05,
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 layers_to_transform=list(range(LAYERS_FROM, 24)), task_type="CAUSAL_LM")
START = 0
if os.environ.get("RESUME", "0") == "1" and os.path.exists(f"{OUT}/state.json"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, OUT, is_trainable=True)
    START = json.load(open(f"{OUT}/state.json"))["step"]
    print(f"resuming from step {START}", flush=True)
else:
    model = get_peft_model(model, cfg)
model.train()
trainable = [p for p in model.parameters() if p.requires_grad]
print(f"trainable {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))
def lr_at(step):
    if step < WARMUP: return LR * (step + 1) / WARMUP
    prog = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/train_log.jsonl", "a", encoding="utf-8")
t0 = time.time(); losses = []; toks = 0
for step in range(START, STEPS):
    s = samples[random.randrange(len(samples))]
    x = s["ids"].long().unsqueeze(0)
    labels = x.clone(); labels[:, :s["prompt_len"]] = -100
    lr = lr_at(step)
    for g in opt.param_groups: g["lr"] = lr
    out = model(input_ids=x, labels=labels)
    out.loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    losses.append(out.loss.item()); toks += x.shape[1]
    if step % 10 == 0 or step == STEPS - 1:
        el = time.time() - t0; avg = sum(losses[-10:]) / len(losses[-10:])
        rec = {"step": step, "loss": round(out.loss.item(), 4), "avg10": round(avg, 4), "lr": round(lr, 6),
               "elapsed_s": round(el), "tok_per_s": round(toks / el, 1), "ntok": int(x.shape[1])}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"step {step:4d} loss {out.loss.item():.4f} avg10 {avg:.4f} lr {lr:.2e} {rec['tok_per_s']} tok/s {el:.0f}s", flush=True)
    if (step + 1) % SAVE_EVERY == 0:
        model.save_pretrained(OUT); json.dump({"step": step + 1}, open(f"{OUT}/state.json", "w"))
print("TRAIN DONE", flush=True)
model.save_pretrained(OUT)
json.dump({"steps": STEPS, "seq": SEQ, "lr": LR, "lora_r": LORA_R, "layers_from": LAYERS_FROM,
           "final_avg10_loss": sum(losses[-10:]) / 10, "tokens_seen": toks}, open(f"{OUT}/train_meta.json", "w"), indent=2)