# 代码特训实验报告：让最小模型写 Python

**日期**：2026-12-19　**机器**：云主机（2 核 CPU / 4 GB 内存 / 无 GPU）

## 先回答你的目标

你要的是"非常非常会写代码，最好训练到 DeepSeek 级"。**这台机器上做不到**，差距不是几倍，是几十万倍：

| | DeepSeek-V3 | 这台机器 |
|---|---|---|
| 参数 | 671B（MoE，激活 37B） | 0.494B |
| 训练数据 | 14.8T tokens | 9 万 tokens（本轮实际看到） |
| 算力 | 约 279 万 H800 GPU·小时 | 2 核 CPU |
| 按这台机器的速度（~34 tok/s）训 14.8T tokens | — | 需要约 **1.4 万年** |

所以本轮我按"这台机器能卷到的最高水平"来做：把底模换成**最小的代码专用开源模型 Qwen2.5-Coder-0.5B-Instruct**，再用 18,612 条 Python 代码指令数据做 LoRA 微调"教它写代码"，然后用**能真正跑测试的 12 道编程题**验收。

## 做了什么

- 底模：`Qwen2.5-Coder-0.5B-Instruct`（0.494B 参数，代码专用）
- 数据：`iamtarun/python_code_instructions_18k_alpaca`，18,612 条 instruction→Python 代码（截到 384 token 内 17,819 条）
- 方法：LoRA（r=32，最上面 8 层，可训练 5.87M 参数），SFT 损失只算在回答上；lr 2e-4 余弦、600 步、seq≤384、约 45 分钟（中途为绕开内存变慢重启 3 次，权重都正确接续）
- 验收：`eval/code_questions.json` 12 道基础编程题（素数、反转单词、元音计数、FizzBuzz、两数之和、合并有序表、回文、阶乘、去重、斐波那契、词频、二分查找），生成代码后**子进程跑单测**，全过才算分

## 结果

| 指标 | 读书模型（上轮底模） | Qwen2.5-Coder-0.5B 基座 | **代码特训后** |
|---|---|---|---|
| 代码题（12 题，跑单测） | — | **9 / 12** | **8 / 12**（反而少 1 题） |
| 通用 30 题能力评测 | 26 / 30 | 21 / 30 | 22 / 30 |

代码题逐题变化（共 5 题翻转）：

| 题 | 基座 | 特训后 | 原因 |
|---|---|---|---|
| P10 fib | ✗ | ✓ | 基座写循环边界错，特训后改成递归写对 |
| P11 词频 | ✗ | ✓ | 基座忘了 `import collections`，特训后手写字典计数修好 |
| P3 元音计数 | ✓ | ✗ | 特训后写成 `c in "aeiou"`，不区分大小写丢了 |
| P4 FizzBuzz | ✓ | ✗ | `if %3 / elif %5 / elif %15` 顺序写反，15 永远进不到 FizzBuzz |
| P7 回文 | ✓ | ✗ | 去标点后没做 `.lower()` |

**诚实结论**：特训让模型的**代码风格变得干净、简短、像样**（基座爱写很长的 docstring 和示例，特训后直接给函数），也修好了 2 题；但同时**丢掉了 3 题的边界情况**，净分 9→8，**没能让写代码变强**。原因很清楚：0.5B 的容量太小，SFT 600 步、9 万 token 的"教材"它只能记住样式套路，学不到真正的编程推理。通用能力 21→22 基本持平（噪声范围内），没被教坏。

训练损失最后降到 0.047——基本是把训练样本背下来了，所以评测换 12 道没见过的题才会现出原形。

## 产物

| 文件 | 说明 |
|---|---|
| `out/lora_code/` | 代码特训 LoRA 适配器（23 MB，基座换成 Qwen2.5-Coder-0.5B-Instruct 加载） |
| `qwen2.5-coder-0.5b-code-lora.zip` | 上面适配器的打包（23 MB，可直接传 GitHub） |
| `eval/code_questions.json` | 12 道带单测的代码题 |
| `eval/code_base.jsonl` / `code_after.jsonl` | 特训前后逐题代码与测试结果 |
| `eval/coder_base_general.jsonl` / `coder_after_general.jsonl` | 通用 30 题前后对比 |
| `scripts/train_lora_code.py` | SFT 训练脚本（可复现） |

加载方式：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-Coder-0.5B-Instruct", torch_dtype="auto")
model = PeftModel.from_pretrained(base, "out/lora_code")
```

## 想真的"非常会写代码"，路只有三条

1. **换机器**：≥16 GB 内存 + 一张 16 GB 显存的 GPU（如 4090/A100 租用）。这样可训 Qwen2.5-Coder-7B + LoRA，用 5 万条以上代码数据跑几千步，才谈得上"写代码变强"。
2. **直接上更大基座**：DeepSeek-Coder-V2-Lite（16B）/ Qwen2.5-Coder-32B 这些开源权重，配合足够显存跑推理，不需要我们训练。
3. **调 API**：DeepSeek 官方 API，就是真 DeepSeek 水平，但那是云端不是本地模型。

现在这台机器的成果：`Qwen2.5-0.5B + 古籍 LoRA`（上轮）+ `Qwen2.5-Coder-0.5B + 代码 LoRA`（本轮），两个适配器各 23 MB，都可以直接上传你的 GitHub。要继续往哪个方向走，等你定了我再动手。