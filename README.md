# min-llm-lab

在一台只有 **2 核 CPU / 4 GB 内存 / 无 GPU** 的云主机上做的"最小可用本地模型"实验：用 **LoRA** 让最小的开源模型去读书、去写代码，并用可执行的评测看看到底有没有变强。

> 结论均来自本仓库 `eval/` 下的真实记录，没有美化。

## 两个模型

| 实验 | 底模 | 训练方式 | 数据 | 结果 |
|---|---|---|---|---|
| 读书 | Qwen2.5-0.5B-Instruct（0.494B） | LoRA r=32（顶部 8 层），续训练 600 步，66 分钟 | 254 本中文古籍（5100 万字，取 23 万 token 训练） | 古籍留出文本 PPL **66.71 → 62.61（-6.1%）**；30 题能力评测 26/30 → 26/30（持平） |
| 代码特训 | Qwen2.5-Coder-0.5B-Instruct（0.494B） | LoRA r=32（顶部 8 层），SFT 600 步，约 45 分钟 | 18,612 条 Python 指令数据 | 12 道带单测的代码题 **9/12 → 8/12**；通用 30 题 21/30 → 22/30 |

大白话：**书读进去了（PPL 降了 6%），但 0.5B 的"智力"没涨**；代码特训让代码风格更干净（修好 2 题：fib、word_count），但丢了 3 题的边界情况（元音大小写、FizzBuzz 分支顺序、回文 lower），净分 9→8 —— 0.5B 容量太小，600 步把它训成了"背样本"（loss 0.047）。

## 仓库结构

```
lora_books/       读书 LoRA 适配器（23 MB）：adapter_model.safetensors + adapter_config.json + 训练日志
lora_code/        代码 LoRA 适配器（23 MB）：同上
scripts/
  train_lora.py        古籍语料 LoRA 续训（随机取书 → 取 5%~95% 区间 → 随机起点 → 384 token 因果 LM）
  train_lora_code.py   Python 代码指令 LoRA SFT（只对 assistant 回答 token 算 loss）
  eval_run.py          30 题通用能力评测（常识/数学/语言/逻辑/指令/代码/书籍）
  eval_code.py         12 道编程题：生成 → 抽代码块 → 子进程跑单测 → 判分
  eval_ppl.py          古籍留出文本 PPL（每本书最后 8%，训练从不采样）
eval/
  questions.json, code_questions.json     题目
  base.jsonl, after.jsonl                 读书前后 30 题逐题答案
  ppl_base.json, ppl_step100/300/after    读书前后 PPL
  code_base.jsonl, code_after.jsonl       代码特训前后逐题代码与单测结果
  coder_base_general.jsonl, coder_after_general.jsonl  代码模型通用能力前后对比
REPORT.md         读书实验报告
REPORT_CODE.md    代码特训实验报告
```

## 怎么加载适配器

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ① 读书模型
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype="auto")
model = PeftModel.from_pretrained(base, "lora_books")

# ② 代码模型
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", torch_dtype="auto")
model = PeftModel.from_pretrained(base, "lora_code")

# 推理（沿用 Qwen 的 chat template）
msgs = [{"role": "user", "content": "写一个 Python 函数 is_prime(n)，判断 n 是否为素数"}]
text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
out = model.generate(**tok(text, return_tensors="pt"), max_new_tokens=256, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

## 复现代码

训练超参都是一行环境变量，脚本会先把语料/数据 token 化缓存到 `books/`、`code_data/`：

```bash
# 读书（需先准备 books/txt/*.txt：Mxode/Chinese-Classics-Partial 解压）
STEPS=600 SEQ=384 LR=2e-4 LORA_R=32 LAYERS_FROM=16 python3 scripts/train_lora.py

# 代码（需先准备 code_data/train.parquet：iamtarun/python_code_instructions_18k_alpaca）
STEPS=600 SEQ=384 LR=2e-4 LORA_R=32 LAYERS_FROM=16 python3 scripts/train_lora_code.py

# 评测
python3 scripts/eval_run.py out/base_qwen2.5-0.5b-instruct out/lora_books eval/after.jsonl
python3 scripts/eval_ppl.py out/lora_books eval/ppl_after.json
python3 scripts/eval_code.py out/base_qwen2.5-coder-0.5b-instruct out/lora_code eval/code_after.jsonl
```

## 数据来源与许可

- 基座：`Qwen/Qwen2.5-0.5B-Instruct`、`Qwen/Qwen2.5-Coder-0.5B-Instruct`（Apache-2.0）
- 古籍语料：`Mxode/Chinese-Classics-Partial`（CC-BY-SA-4.0，265 个 txt，清洗后 254 本）
- 代码指令数据：`iamtarun/python_code_instructions_18k_alpaca`（18,612 条）

## 想更进一步

这台机器上 0.5B 的"智力"就是天花板（1.5B 光权重 3 GB 内存放不下）。要真的"很会写代码"，需要 ≥16 GB 显存的 GPU 训 7B 级 LoRA，或者直接跑 16B+ 的开源仓库，或调 DeepSeek API。