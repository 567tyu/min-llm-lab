#!/usr/bin/env python3
"""代码能力评测：生成代码 -> 抽取代码块 -> 子进程跑单测 -> 记录通过情况。
用法: python3 scripts/eval_code.py <model_path> <adapter|none> <out.jsonl> [max_new=260]
"""
import sys, json, os, re, time, subprocess, tempfile
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(2)
model_path, adapter, out_file = sys.argv[1], sys.argv[2], sys.argv[3]
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 260

tok = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
if adapter != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, adapter)
model.eval()

qs = json.load(open("eval/code_questions.json", encoding="utf-8"))
done = set()
if os.path.exists(out_file):
    for line in open(out_file, encoding="utf-8"):
        done.add(json.loads(line)["id"])

def extract_code(text):
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if m:
        return m.group(1)
    return text

def run_tests(code, test):
    src = code + "\n\n" + test + "\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(src); path = f.name
    try:
        r = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=10)
        ok = r.returncode == 0 and "ALL_TESTS_PASSED" in r.stdout
        err = (r.stderr or "")[-300:]
    except Exception as e:
        ok, err = False, str(e)
    finally:
        os.unlink(path)
    return ok, err

t0 = time.time()
with open(out_file, "a", encoding="utf-8") as f:
    for i, item in enumerate(qs):
        if item["id"] in done:
            continue
        text = tok.apply_chat_template([{"role": "user", "content": item["q"]}], add_generation_prompt=True, tokenize=False)
        ids = tok(text, return_tensors="pt").input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        ans = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
        code = extract_code(ans)
        ok, err = run_tests(code, item["test"])
        rec = {"id": item["id"], "q": item["q"], "ans": ans, "code": code, "pass": ok, "err": err}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(f"[{i+1}/{len(qs)}] {item['id']} pass={ok} ({time.time()-t0:.0f}s)", flush=True)
print("CODE EVAL DONE", out_file, f"{time.time()-t0:.0f}s")