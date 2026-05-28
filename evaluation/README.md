# Evaluation

Evaluation script for AuthTrace, computing three LLM-judged metrics:

| Metric | Description | Range |
|--------|-------------|-------|
| **AC** | Answer Correctness — holistic 0–3 rubric (claim coverage + irrelevant content penalty) | 0–100 |
| **ER** | Evidence Recall — gold evidence covered by predicted pack | 0–100 |
| **EP** | Evidence Precision — predicted evidence matching gold | 0–100 |

## Setup

```bash
pip install -r requirements.txt

export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional, for compatible endpoints
```

## Usage

```bash
python judge.py \
    --gold ../data/authtrace.jsonl \
    --predictions your_predictions.jsonl \
    --output ./results \
    --model gpt-4o \
    --workers 4
```

## Prediction Format

JSONL file, one JSON object per line:

```json
{
    "id": "luxun_q_000001",
    "answer": "System's predicted answer...",
    "context_pack": [
        {"doc_id": "19_027_人生识字胡涂始", "text": "Retrieved passage..."},
        {"doc_id": "19_035_非有复译不可", "text": "Another passage..."}
    ]
}
```

- `id` (required): Must match `id` in gold file.
- `answer` (required): System's generated answer.
- `context_pack` (optional): Evidence pack. Required for ER/EP; if omitted, only AC is computed.

## Output

- `instance_scores.jsonl` — Per-instance metrics.
- `summary.json` — Aggregated metrics (overall / by fan-in setting / by author).

## AC Scoring Rubric

| Score | Meaning |
|-------|---------|
| 3 | All core claims covered, focused and accurate |
| 2 | Most claims covered, minor gaps or some irrelevant content |
| 1 | ~Half claims covered, or substantial irrelevant content |
| 0 | Claims uncovered, critical errors, or completely irrelevant |

Final metric: `AC = score / 3 × 100`

## Notes

- Deterministic fast-path: exact/substring matches skip the LLM judge, reducing cost.
- Evidence canonicalization: predicted packs are segmented at ~120 tokens for fair comparison.
- Recommended judge: GPT-4o or equivalent strong model for reliable results.
