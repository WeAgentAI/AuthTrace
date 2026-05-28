# AuthTrace Construction Pipeline

This directory contains the dataset construction pipeline used to build the AuthTrace benchmark, as described in the paper:

> **AuthTrace: Diagnosing Evidence Construction in Thematically Dense Single-Author Corpora**
> Xiaoqing Wu, Feifei Li, Haoliang Ming, Wenhui Que. 2026. arXiv:2605.25382.
> https://arxiv.org/abs/2605.25382

If you use this code or dataset, please cite:

```bibtex
@misc{wu2026authtracediagnosingevidenceconstruction,
      title={AuthTrace: Diagnosing Evidence Construction in Thematically Dense Single-Author Corpora}, 
      author={Xiaoqing Wu and Feifei Li and Haoliang Ming and Wenhui Que},
      year={2026},
      eprint={2605.25382},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.25382}, 
}
```

## Pipeline Overview

The construction pipeline consists of 8 steps that transform raw author corpora into the final benchmark dataset:

```
Raw Author Texts
    │
    ▼
Step 1: Document Filtering (LLM-based)
    │   Classify documents as suitable for author-grounded QA
    │   Model: Qwen3.5-397B-A17B
    ▼
Step 2: Rule-based Selection
    │   Apply length threshold (≥800 chars) and genre constraints
    ▼
Step 3: Theme Annotation (LLM-based)
    │   Assign canonical themes, quality scores, and keep flags
    │   Model: Qwen3.5-397B-A17B
    ▼
Step 4: Quality-based Final Selection
    │   Apply theme-focus ≥5 and QA-suitability ≥5 thresholds
    ▼
Step 5: Single-Document QA Generation (LLM-based)
    │   Generate local_grounding instances from individual articles
    │   Model: Claude Opus 4.6
    ▼
Step 6: Multi-Document QA Generation (LLM-based)
    │   Generate cross-document instances from same-theme groups
    │   Model: Claude Opus 4.6
    ▼
Step 7: Aggregation
    │   Merge, validate, deduplicate, assign instance IDs
    ▼
Step 8: Final Export
        Apply filtering and export as authtrace.jsonl
```

## Requirements

```bash
pip install -r requirements.txt
```

## Configuration

All LLM-dependent steps (1, 3, 5, 6) require access to an OpenAI-compatible API endpoint. Configure via environment variables:

```bash
export LLM_BASE_URL="http://your-api-endpoint/v1"
export LLM_MODEL="your-model-name"
export LLM_API_KEY="your-api-key"
```

Or pass directly via command-line arguments (`--llm_base_url`, `--llm_model`, `--llm_api_key`).

## Running the Pipeline

### Step 1: Document Filtering

Uses an LLM to classify each document in an author's corpus, determining whether it contains nonfiction prose where the author's own viewpoint is dominant.

```bash
python step1_document_filter.py \
    --author_dir /path/to/luxun/txt_files \
    --output_dir output/step1/luxun \
    --author_name luxun \
    --llm_model "Qwen3.5-397B-A17B"
```

### Step 2: Rule-based Selection

Apply deterministic rules: minimum 800 character length, genre filtering.

```bash
python step2_rule_selection.py \
    --author_dir /path/to/luxun/txt_files \
    --selection_results output/step1/luxun/luxun_selection_results.jsonl \
    --output_dir output/step2/luxun \
    --output_prefix luxun \
    --require_keep \
    --min_len 800
```

### Step 3: Theme Annotation

Assign canonical themes (from a fixed taxonomy of 11 themes), quality scores, and keep flags.

```bash
python step3_theme_annotation.py \
    --input_dir output/step2/luxun \
    --output_dir output/step3/luxun \
    --author_name luxun \
    --llm_model "Qwen3.5-397B-A17B"
```

### Step 4: Quality Selection

Filter by theme-focus ≥ 5 and QA-suitability ≥ 5.

```bash
python step4_quality_selection.py \
    --annotation_path output/step3/luxun/luxun_theme_annotations.json \
    --output_dir output/step4/luxun \
    --output_prefix luxun \
    --keep_only \
    --min_theme_focus 5 \
    --min_qa_score 5
```

### Step 5: Single-Document QA Generation

Generate local grounding instances (fan-in = 1) from individual articles.

```bash
python step5_single_doc_generation.py \
    --annotation_path output/step4/luxun/luxun_selected_annotations.json \
    --corpus_dir output/step2/luxun \
    --output_dir output/step5/luxun \
    --author_id luxun \
    --llm_model "claude-opus-4-6" \
    --temperature 0.2 \
    --max_tokens 24000 \
    --instances_per_doc 3
```

### Step 6: Multi-Document QA Generation

Generate cross-document instances from same-theme document groups.

```bash
python step6_multi_doc_generation.py \
    --annotation_path output/step4/luxun/luxun_selected_annotations.json \
    --corpus_dir output/step2/luxun \
    --output_dir output/step6/luxun \
    --author_id luxun \
    --theme "文学理论与写作" \
    --llm_model "claude-opus-4-6" \
    --temperature 0.2 \
    --max_tokens 24000
```

### Step 7: Aggregation

Merge all single-doc and multi-doc instances across authors.

```bash
python step7_aggregate.py \
    --single_dir output/step5 \
    --multi_dir output/step6 \
    --output_dir output/step7
```

### Step 8: Final Export

Export the final benchmark in JSONL format.

```bash
python step8_export.py \
    --input_path output/step7/authortrace_dataset.json \
    --output_dir output/final
```

## Key Design Decisions (from the paper)

1. **Document Selection**: Nonfiction prose where author's viewpoint is dominant; ≥800 Chinese characters.
2. **Theme Taxonomy**: 11 canonical themes covering literary, social, political, biographical, embodied, emotional, spatial, and educational concerns.
3. **Single-doc Generation**: Up to 3 instances per article; queries must avoid title leakage and use "作者" instead of the author's name.
4. **Multi-doc Generation**: Low-fan-in (5 docs → 2-3 evidence docs) and high-fan-in (8 docs → 5+ evidence docs) passes.
5. **Quality Control**: Fan-in is recomputed from actual evidence rather than generation mode; instances filtered for query validity, evidence-answer support, and quote-document consistency.

## Instance Schema

Each final instance contains:

```json
{
  "instance_id": "luxun_000001",
  "author_id": "luxun",
  "query": "...",
  "task_type": "local_grounding | thematic_synthesis | contrastive_reasoning | diachronic_evolution",
  "fan_in": 1,
  "gold_source_docs": ["doc_id_1"],
  "gold_evidence_units": [{"doc_id": "doc_id_1", "text": "quoted span"}],
  "gold_claim_units": ["atomic claim 1", "atomic claim 2"],
  "reference_answer": "..."
}
```

## Notes

- Steps 1 and 3 use Qwen3.5-397B-A17B for document classification and theme annotation.
- Steps 5 and 6 use Claude Opus 4.6 for QA instance generation.
- The `llm_client.py` module provides a generic OpenAI-compatible interface. Users should configure their own API endpoints.
- The final benchmark contains 2,099 instances: 1,285 single-doc, 552 low multi-doc, 262 high multi-doc.
