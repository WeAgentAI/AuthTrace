# AuthTrace

**A Diagnostic Benchmark for Evidence Construction in Thematically Dense Single-Author Corpora**

[![License: CC BY-SA 4.0](https://img.shields.io/badge/Data-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
[![License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

AuthTrace is the first diagnostic benchmark that places all major evidence-construction paradigms — chunk retrieval, agent memory, knowledge-graph traversal, and thematic indexing — on a single corpus and query set. It provides **2,099** instances with exhaustive gold evidence and a **fan-in gradient** as the primary diagnostic axis.

## Overview

| Statistic | Value |
|-----------|-------|
| Total instances | 2,099 |
| Authors | 5 (Lu Xun, Zhou Zuoren, Zhu Ziqing, Xiao Hong, Yu Dafu) |
| Articles in corpus | 860 |
| Total characters | ~2M |
| Fan-in range | 1–6 |
| Task types | Local grounding, Contrastive reasoning, Thematic synthesis, Diachronic evolution |

### Fan-in Distribution

| Setting | Fan-in | # Questions |
|---------|--------|-------------|
| Single-doc | 1 | 1,285 |
| Low multi-doc | 2–3 | 624 |
| High multi-doc | ≥4 | 190 |

## Quick Start

```python
import json

# Load the benchmark
with open("data/authtrace.jsonl", "r", encoding="utf-8") as f:
    instances = [json.loads(line) for line in f]

print(f"Loaded {len(instances)} instances")

# Example instance
inst = instances[0]
print(f"Query: {inst['query']}")
print(f"Fan-in: {inst['fan_in']}")
print(f"Gold evidence units: {len(inst['gold_evidence_units'])}")
print(f"Gold claim units: {len(inst['gold_claim_units'])}")
```

## Repository Structure

```
AuthTrace/
├── data/
│   ├── authtrace.jsonl          # Full benchmark (2,099 instances)
│   ├── by_author/               # Same data split by author
│   │   ├── luxun.jsonl
│   │   ├── zhouzuoren.jsonl
│   │   ├── zhuziqing.jsonl
│   │   ├── xiaohong.jsonl
│   │   └── yudafu.jsonl
│   └── README.md                # Data card
├── corpus/                      # Source texts (860 articles)
│   ├── luxun/                   # 276 articles
│   ├── zhouzuoren/              # 305 articles
│   ├── zhuziqing/               # 136 articles
│   ├── xiaohong/                # 64 articles
│   ├── yudafu/                  # 79 articles
│   └── README.md
├── evaluation/
│   ├── judge.py                 # Evaluation script (AC, ER, EP)
│   ├── requirements.txt
│   └── README.md
├── LICENSE
└── README.md
```

## Evaluation

AuthTrace uses three LLM-judged metrics:

- **Answer Correctness (AC)**: Holistic 0–3 rubric (normalized to 0–100) evaluating gold claim coverage and irrelevant content.
- **Evidence Recall (ER)**: Fraction of gold evidence units covered by the predicted evidence pack (×100).
- **Evidence Precision (EP)**: Fraction of predicted evidence units that match gold evidence (×100).

### Running Evaluation

```bash
cd evaluation
pip install -r requirements.txt

export OPENAI_API_KEY="your-api-key"

python judge.py \
    --gold ../data/authtrace.jsonl \
    --predictions your_predictions.jsonl \
    --output ./results \
    --model gpt-4o
```

See [`evaluation/README.md`](evaluation/README.md) for detailed instructions and prediction format.

## Instance Schema

Each instance in `authtrace.jsonl` contains:

| Field | Type | Description |
|-------|------|-------------|
| `id` | string | Unique instance identifier |
| `author_id` | string | Author key (`luxun`, `zhouzuoren`, etc.) |
| `author_name` | string | English author name |
| `question_type` | string | `single_doc` or `multi_doc` |
| `task_type` | string | `local_grounding`, `contrastive_reasoning`, `thematic_synthesis`, or `diachronic_evolution` |
| `fan_in` | int | Number of distinct source documents in gold evidence |
| `query` | string | The question (Chinese) |
| `gold_source_docs` | list[str] | Document IDs contributing to the answer |
| `gold_evidence_units` | list[obj] | Quoted evidence spans with `doc_id` and `text` |
| `gold_claim_units` | list[str] | Atomic claims the answer must cover |
| `reference_answer` | string | Concise reference answer |

## Citation

If you use AuthTrace in your research, please cite:

```bibtex
@inproceedings{authtrace2025,
    title={AuthTrace: Diagnosing Evidence Construction in Thematically Dense Single-Author Corpora},
    author={Anonymous},
    booktitle={Under review},
    year={2025}
}
```

## License

- **Data and corpus**: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- **Code**: [MIT License](https://opensource.org/licenses/MIT)

The source texts are public-domain works by early 20th-century Chinese prose writers.
