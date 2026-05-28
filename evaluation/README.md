# Evaluation

本目录包含 AuthTrace 的 LLM-based 评测脚本，实现论文中的三项指标：

- **Answer Correctness (AC)**: Holistic 0–3 评分（归一化到 0–100），同时考虑 gold claim 覆盖度和无关内容惩罚
- **Evidence Recall (ER)**: Gold evidence units 被预测 context pack 覆盖的比例 (×100)
- **Evidence Precision (EP)**: 预测 evidence units 命中 gold evidence 的比例 (×100)

## 安装依赖

```bash
pip install -r requirements.txt
```

需要一个 OpenAI 兼容的 LLM API（如 OpenAI、Azure OpenAI、vLLM、Ollama 等支持 `/v1/chat/completions` 的端点）。

## 配置

```bash
export OPENAI_API_KEY="your-api-key"
# 可选：设置自定义 base URL
export OPENAI_BASE_URL="https://api.openai.com/v1"
```

## 运行

```bash
python judge.py \
    --gold ../data/authtrace.jsonl \
    --predictions your_predictions.jsonl \
    --output ./results \
    --model gpt-4o \
    --workers 4
```

## 预测文件格式

JSONL 格式，每行一个 JSON 对象：

```json
{
    "id": "luxun_q_000001",
    "answer": "系统生成的回答文本...",
    "context_pack": [
        {"doc_id": "19_027_人生识字胡涂始", "text": "检索到的段落文本..."},
        {"doc_id": "19_035_非有复译不可", "text": "另一个检索段落..."}
    ]
}
```

| 字段 | 是否必须 | 说明 |
|------|---------|------|
| `id` | 必须 | 与 `authtrace.jsonl` 中的 `id` 字段匹配 |
| `answer` | 必须 | 系统生成的回答 |
| `context_pack` | 可选 | 系统产出的 evidence pack，提供后才会计算 ER/EP；不提供则只计算 AC |

## 输出

脚本产出两个文件：

- `instance_scores.jsonl` — 逐条实例的评分及详细判断
- `summary.json` — 汇总指标（overall / 按 fan-in setting / 按 author）

## 评测细节

1. **确定性快速路径**：对于精确匹配或子串包含的情况，直接判定覆盖/命中，无需调用 LLM，显著降低 API 开销。
2. **Evidence 规范化切分**：系统输出的 context pack 会被按句子边界切分为 ~120 token 的标准片段，确保不同系统的粒度可比。
3. **推荐 Judge 模型**：建议使用 GPT-4o、Qwen-72B+ 等强模型作为 judge，以获得可靠结果。

## AC 评分标准

| 分数 | 含义 |
|------|------|
| 3 (Excellent) | 所有核心 claims 覆盖，答案聚焦准确 |
| 2 (Good) | 大部分 claims 覆盖，少量遗漏或少量无关内容 |
| 1 (Partial) | 约一半 claims 覆盖，或较多无关内容干扰 |
| 0 (Incorrect) | 核心 claims 未覆盖，或关键错误/完全无关 |

最终指标 AC = score / 3 × 100
