# AuthTrace Data Card

## Overview

AuthTrace is a diagnostic benchmark for evidence construction in thematically dense single-author corpora. Each instance contains a query, exhaustive gold evidence (quoted spans with document provenance), atomic gold claims, and a reference answer.

## Schema

Each line in `authtrace.jsonl` is a JSON object:

```json
{
    "id": "luxun_q_000001",
    "author_id": "luxun",
    "author_name": "Lu Xun",
    "question_type": "multi_doc",
    "task_type": "contrastive_reasoning",
    "fan_in": 2,
    "query": "...",
    "gold_source_docs": ["doc_id_1", "doc_id_2"],
    "gold_evidence_units": [
        {"doc_id": "doc_id_1", "text": "quoted source span"},
        {"doc_id": "doc_id_2", "text": "another quoted span"}
    ],
    "gold_claim_units": ["atomic claim 1", "atomic claim 2"],
    "reference_answer": "concise reference answer..."
}
```

## Statistics

### Per Author

| Author | ID | Instances |
|--------|-----|-----------|
| Lu Xun | `luxun` | 797 |
| Zhou Zuoren | `zhouzuoren` | 451 |
| Zhu Ziqing | `zhuziqing` | 347 |
| Xiao Hong | `xiaohong` | 243 |
| Yu Dafu | `yudafu` | 261 |
| **Total** | — | **2,099** |

### By Fan-in Setting

| Setting | Fan-in | Count |
|---------|--------|-------|
| Single-doc | 1 | 1,285 |
| Low multi-doc | 2 | 552 |
| High multi-doc | ≥3 | 262 |

### By Task Type

| Task Type | Count |
|-----------|-------|
| `local_grounding` | 1,285 |
| `contrastive_reasoning` | 430 |
| `thematic_synthesis` | 368 |
| `diachronic_evolution` | 16 |

## Quality Assurance

All 2,099 instances passed an automated quality audit checking:
- **Query validity**: No title leakage, no source-range phrasing, bounded answer scope.
- **Evidence-answer support**: Reference answer is licensed by the quoted evidence; gold claims are covered.
- **Quote-document consistency**: Every quoted span aligns with its declared source document.

A human spot-check on 200 randomly sampled instances finds 97.0% overall validity.

## File Organization

- `authtrace.jsonl` — Complete benchmark (2,099 instances).
- `by_author/*.jsonl` — Same data split by author.

## Document IDs

Document IDs in `gold_source_docs` and `gold_evidence_units[].doc_id` correspond to filenames (without `.txt` extension) in the `corpus/` directory. For example, `"19_027_人生识字胡涂始"` maps to `corpus/luxun/19_027_人生识字胡涂始.txt`.
