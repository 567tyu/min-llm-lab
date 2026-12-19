#!/usr/bin/env python3
"""LoRA 续训：让 Qwen2.5-0.5B-Instruct 读中文古籍。
每一步从随机一本书的随机位置取连续 seq_len 个 token，做因果语言建模。
"""
import os, sys, time, math, random, json, glob
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

torch.set_num_threads(2)
SEED = 42; random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

MODEL = "out/base_qwen2.5-0.5b-instruct"
OUT = "out/lora_books"
STEPS = int(os.environ.get("STEPS", "600"))
SEQ = int(os.environ.get("SEQ", "384"))
LR = float(os.environ.get("LR", "2e-4"))
LORA_R = int(os.environ.get("LORA_R", "32"))
LAYERS_FROM = int(os.environ.get("LAYERS_FROM", "16"))
WARMUP = int(os.environ.get("WARMUP", "30"))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "100"))
CACHE = "books/token_cache.pt"

# ---------- 1. 语料 -> token 缓存 ----------
if os.path.exists(CACHE):
    cache = torch.load(CACHE, weights_only=False)
    book_tokens = cache["books"]
else:
    tok = AutoTokenizer.from_pretrained(MODEL)
    files = sorted(glob.glob("books/txt/*.txt"))
    random.Random(SEED).shuffle(files)
    book_tokens = []
    for f in files:
        t = open(f, encoding="utf-8", errors="ignore").read()
        lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
        text = "\n".join(lines)
        if len(text) < 500:
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > SEQ * 4:  # 每本至少留 2 个 seq 的余量
            book_tokens.append(torch.tensor(ids, dtype=torch.int32))
    torch.save({"books": book_tokens}, CACHE)
    print(f"tokenized {len(book_tokens)} books, total {sum(len(b) for b in book_tokens)/1e6:.2f}M tokens", flush=True)

# ---------- 2. 模型 + LoRA ----------
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
cfg = LoraConfig(r=LORA_R, lora_alpha=LORA_R * 2, lora_dropout=0.05,
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 layers_to_transform=list(range(LAYERS_FROM, 24)), task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
START = 0
if os.environ.get("RESUME", "0") == "1" and os.path.exists(f"{OUT}/state.json"):
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, OUT, is_trainable=True)
    START = json.load(open(f"{OUT}/state.json"))["step"]
    print(f"resuming from step {START}", flush=True)
model.train()
trainable = [p for p in model.parameters() if p.requires_grad]
n_tr = sum(p.numel() for p in trainable)
print(f"trainable {n_tr/1e6:.2f}M params; steps={STEPS} seq={SEQ} lr={LR} r={LORA_R} layers>={LAYERS_FROM}", flush=True)

opt = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01, betas=(0.9, 0.95))

def lr_at(step):
    if step < WARMUP:
        return LR * (step + 1) / WARMUP
    prog = (step - WARMUP) / max(1, STEPS - WARMUP)
    return LR * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * prog)))

os.makedirs(OUT, exist_ok=True)
log = open(f"{OUT}/train_log.jsonl", "a", encoding="utf-8")
t0 = time.time(); losses = []
for step in range(START, STEPS):
    # 随机选一本书（每本书等概率，保证覆盖面广），取中间 90% 区域内随机起点
    bi = random.randrange(len(book_tokens))
    b = book_tokens[bi]
    lo, hi = int(len(b) * 0.05), int(len(b) * 0.95) - SEQ
    if hi <= lo: hi = len(b) - SEQ
    start = random.randint(max(0, lo), max(0, hi))
    x = b[start:start + SEQ].long().unsqueeze(0)
    lr = lr_at(step)
    for g in opt.param_groups: g["lr"] = lr
    out = model(input_ids=x, labels=x)
    loss = out.loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    losses.append(loss.item())
    if step % 10 == 0 or step == STEPS - 1:
        el = time.time() - t0
        avg = sum(losses[-10:]) / len(losses[-10:])
        rec = {"step": step, "loss": round(loss.item(), 4), "avg10": round(avg, 4), "lr": round(lr, 6),
               "elapsed_s": round(el), "tok_per_s": round((step + 1) * SEQ / el, 1)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(f"step {step:4d} loss {loss.item():.4f} avg10 {avg:.4f} lr {lr:.2e} {rec['tok_per_s']} tok/s {el:.0f}s", flush=True)
    if (step + 1) % SAVE_EVERY == 0:
        model.save_pretrained(OUT)
        json.dump({"step": step + 1}, open(f"{OUT}/state.json", "w"))
print("TRAIN DONE", flush=True)
model.save_pretrained(OUT)
json.dump({"steps": STEPS, "seq": SEQ, "lr": LR, "lora_r": LORA_R, "layers_from": LAYERS_FROM,
           "final_avg10_loss": sum(losses[-10:]) / 10, "tokens_seen": STEPS * SEQ},
          open(f"{OUT}/train_meta.json", "w"), indent=2)