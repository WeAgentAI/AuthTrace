#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 5: Single-Document QA Instance Generation

Generate single-document QA instances using an LLM (Claude Opus 4.6 in the paper).

From the paper (Appendix A.3):
- For each sampled article, the model receives the article text, author identifier,
  primary theme, document identifier, and title.
- The output is a JSON object containing an instance list.
- Each instance must be answerable from the current article alone.
- Gold evidence units are direct quotations from the article.
- Default: up to 3 instances per article, temperature 0.2, max 24000 tokens.

Usage:
    python step5_single_doc_generation.py \
        --annotation_path /path/to/selected_annotations.json \
        --corpus_dir /path/to/corpus \
        --output_dir /path/to/output \
        --author_id luxun
"""

import argparse
import json
import random
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_client import create_llm_client, generate_with_retries, try_parse_json


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 5: Single-document QA generation for AuthTrace."
    )
    p.add_argument("--annotation_path", required=True,
                   help="Selected annotations JSON from Step 4.")
    p.add_argument("--corpus_dir", required=True,
                   help="Directory containing article txt files.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--author_id", required=True,
                   help="Author identifier (e.g., luxun).")

    # Sampling
    p.add_argument("--themes", default=None,
                   help="Comma-separated themes to process (default: all).")
    p.add_argument("--target_docs", type=int, default=None,
                   help="Max articles to sample (default: all).")
    p.add_argument("--max_per_theme", type=int, default=None)
    p.add_argument("--random_seed", type=int, default=42)
    p.add_argument("--instances_per_doc", type=int, default=3,
                   help="Target instances per article (default: 3, per paper).")

    # LLM settings
    p.add_argument("--llm_base_url", default=None)
    p.add_argument("--llm_model", default=None,
                   help="LLM model (paper uses Claude Opus 4.6).")
    p.add_argument("--llm_api_key", default=None)
    p.add_argument("--temperature", type=float, default=0.2,
                   help="Generation temperature (default: 0.2, per paper).")
    p.add_argument("--max_tokens", type=int, default=24000,
                   help="Max generation tokens (default: 24000, per paper).")

    # Execution
    p.add_argument("--skip_existing", action="store_true", default=True)
    p.add_argument("--request_interval", type=int, default=8,
                   help="Seconds between LLM calls.")

    return p.parse_args()


# =========================
# Prompts (from paper Appendix B)
# =========================

SINGLE_DOC_SYSTEM_PROMPT = """你是一名极其严格的中文文学 benchmark 标注员。

你的任务是：基于单篇文章全文，直接生成符合标注格式的单文档实例。
你的目标是构造可用于 benchmark 的高质量标注实例，并且输出必须直接符合 instance schema。

====================
一、任务性质
====================
这是 Focused Reading 场景，对应单文档证据构造任务。

你生成的每个实例都必须满足：
1. 它主要依赖当前这篇文章即可回答；
2. 问题的边界必须被本文中的具体细节稳定限定；
3. 回答必须能够由本文中的直接证据支撑；
4. 该实例应适合作为 author-grounded QA benchmark 的单文档样本。

====================
二、题目要求
====================
关于信息隔离：
1. query 不得出现文章标题、篇名、篇目代称、标题谐音、标题缩写、任何会提示检索到该篇文章的信息。
2. query 中一律使用"作者"来称呼本文作者，不要出现本文作者的真名或笔名。
3. query 不要写成"在这篇文章中""本文中""文中"等显式范围提示，而要通过内容细节隐式限定。

关于问题质量：
4. 只有当一个问题能够被当前文章中的独特细节稳定锚定时，才允许生成。如果一个问题即使不看标题，也很可能在作者其他很多文章中同样成立，则不要生成。
5. 不要生成过于抽象、泛化风险很高的问题（如过泛的中心思想题、写作动机题、作者态度总括题、概念界定题），除非题目已被非常具体、低歧义的文内细节强力限定。
6. 每个 query 只能包含一个主要问题，不要在一个 query 中同时要求回答多个方面。

====================
三、证据与答案要求
====================
7. gold_evidence_units 必须直接摘录原文，不得改写，不得总结。每个元素的格式为：
   {"doc_id": "...", "text": "..."}
8. gold_claim_units 必须写成"参考答案应覆盖的核心结论单元"，要清楚、可验证、颗粒度适中。不要只是把 reference_answer 拆碎成同义改写，它们应是回答真正需要覆盖的核心信息点。
9. reference_answer 必须紧凑、明确，并且能够被 gold_evidence_units 支撑。
10. query、gold_claim_units、reference_answer 三者必须彼此一致。

====================
四、输出格式要求
====================
直接输出以下格式的 JSON：
{
  "instances": [
    {
      "query": "...",
      "gold_evidence_units": [
        {"doc_id": "...", "text": "..."}
      ],
      "gold_claim_units": ["...", "..."],
      "reference_answer": "..."
    }
  ]
}

注意：
- 不要输出任何解释文字，不要输出 Markdown，不要加代码围栏。
- 如果当前文章很难稳定地产生高质量实例，可以少输出；宁缺毋滥。
"""


def build_single_doc_user_prompt(
    author_id: str,
    doc_id: str,
    doc_title: str,
    theme: str,
    article_text: str,
    instances_per_doc: int,
) -> str:
    return f"""请基于下面这篇文章全文，生成符合要求的格式的单文档实例。

已知元信息如下（仅供你理解任务，不需要你在输出中重复这些字段）：
- author_id: {author_id}
- theme: {theme}
- 当前唯一允许使用的 doc_id: {doc_id}
- 文章标题（仅供你内部识别，绝对不得出现在 query 中）: {doc_title}

请注意：
1. 这是单文档实例，所有证据都必须来自当前文章。
2. gold_evidence_units 中的 doc_id 必须一律使用：{doc_id}
3. query 必须避免标题泄露，也不要写成"本文中""这篇文章里"之类显式范围提示。
4. query 中一律用"作者"称呼本文作者，不要出现作者的名字。
5. gold_evidence_units 必须直接摘录原文。
6. gold_claim_units 必须是回答应覆盖的核心结论单元。
7. reference_answer 必须是可由证据支撑的简洁标准答案。
8. 输出顶层必须是 JSON object，且只包含一个键：instances

建议生成数量：最多 {instances_per_doc} 个实例。

文章全文如下：
{article_text}

请只输出 JSON。
"""


# =========================
# Data loading and normalization
# =========================

def read_json(path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_annotations(path: str) -> List[Dict[str, Any]]:
    data = read_json(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    raise ValueError("Unsupported annotation format.")


def resolve_article_path(row: Dict[str, Any], corpus_dir: str) -> Path:
    """Resolve article file path from annotation row."""
    filepath = str(row.get("filepath", "")).strip()
    if filepath and Path(filepath).exists():
        return Path(filepath)

    filename = str(row.get("filename", "")).strip()
    p = Path(corpus_dir) / filename
    if p.exists():
        return p

    stem = Path(filename).stem
    p2 = Path(corpus_dir) / f"{stem}.txt"
    if p2.exists():
        return p2

    raise FileNotFoundError(f"Cannot locate: {filename}")


def normalize_evidence_units(raw_units: Any, doc_id: str) -> List[Dict[str, str]]:
    """Normalize evidence units to have correct doc_id."""
    if not isinstance(raw_units, list):
        return []

    fixed = []
    seen = set()
    for item in raw_units:
        if isinstance(item, dict):
            text = str(item.get("text", "")).strip()
        elif isinstance(item, str):
            text = item.strip()
        else:
            continue

        if text:
            key = (doc_id, text)
            if key not in seen:
                seen.add(key)
                fixed.append({"doc_id": doc_id, "text": text})

    return fixed


def normalize_single_instance(
    instance: Dict[str, Any],
    author_id: str,
    theme: str,
    doc_id: str,
) -> Optional[Dict[str, Any]]:
    """Normalize a single generated instance."""
    query = str(instance.get("query", "")).strip()
    reference_answer = str(instance.get("reference_answer", "")).strip()

    if not query or not reference_answer:
        return None

    gold_evidence_units = normalize_evidence_units(
        instance.get("gold_evidence_units", []), doc_id
    )
    gold_claim_units = [
        str(x).strip() for x in instance.get("gold_claim_units", [])
        if str(x).strip()
    ]

    if not gold_evidence_units or not gold_claim_units:
        return None

    return {
        "author_id": author_id,
        "query": query,
        "task_type": "local_grounding",
        "fan_in": "1",
        "theme": theme,
        "gold_source_docs": [doc_id],
        "gold_evidence_units": gold_evidence_units,
        "gold_claim_units": gold_claim_units,
        "reference_answer": reference_answer,
    }


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    single_dir = output_dir / "single_doc"
    output_dir.mkdir(parents=True, exist_ok=True)
    single_dir.mkdir(parents=True, exist_ok=True)

    # Load and filter candidates
    rows = load_annotations(args.annotation_path)
    candidates = [
        r for r in rows
        if r.get("keep_for_benchmark")
        and int(r.get("theme_focus_score", 0) or 0) >= 5
        and int(r.get("qa_suitability_score", 0) or 0) >= 5
    ]

    # Filter by theme if specified
    if args.themes:
        theme_set = {x.strip() for x in args.themes.split(",") if x.strip()}
        candidates = [r for r in candidates if r.get("primary_theme") in theme_set]

    if not candidates:
        raise ValueError("No candidate articles after filtering.")

    # Stratified sampling
    rng = random.Random(args.random_seed)
    if args.max_per_theme or args.target_docs:
        groups = defaultdict(list)
        for r in candidates:
            groups[r.get("primary_theme", "其他")].append(r)

        selected = []
        for theme in sorted(groups.keys()):
            items = groups[theme]
            items.sort(key=lambda x: (-int(x.get("qa_suitability_score", 0) or 0), x.get("filename", "")))
            if args.max_per_theme:
                items = items[:args.max_per_theme]
            selected.extend(items)

        if args.target_docs and len(selected) > args.target_docs:
            rng.shuffle(selected)
            selected = selected[:args.target_docs]

        candidates = selected

    print(f"Step 5: Single-Doc QA Generation")
    print(f"  author_id: {args.author_id}")
    print(f"  candidates: {len(candidates)}")

    # Initialize LLM
    llm_config = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_config["model_name"] = args.llm_model
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key

    client = create_llm_client(llm_config)

    all_instances = []
    failed_docs = []

    for idx, row in enumerate(candidates, start=1):
        article_path = resolve_article_path(row, args.corpus_dir)
        article_text = article_path.read_text(encoding="utf-8")

        theme = row.get("primary_theme", "其他")
        doc_id = Path(row.get("filename", "")).stem
        doc_title = doc_id

        parsed_path = single_dir / f"{doc_id}.instances.json"

        print(f"[{idx}/{len(candidates)}] {row.get('filename')} | theme={theme}")

        # Skip existing
        if args.skip_existing and parsed_path.exists():
            existing = read_json(str(parsed_path))
            instances = existing.get("instances", []) if isinstance(existing, dict) else []
            all_instances.extend(instances)
            print(f"  [SKIP] already processed, instances={len(instances)}")
            continue

        try:
            raw_text = generate_with_retries(
                client,
                prompt=build_single_doc_user_prompt(
                    author_id=args.author_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    theme=theme,
                    article_text=article_text,
                    instances_per_doc=args.instances_per_doc,
                ),
                system_prompt=SINGLE_DOC_SYSTEM_PROMPT,
                max_retries=8,
                retry_base_seconds=20,
            )

            parsed = try_parse_json(raw_text)
            raw_instances = parsed.get("instances", []) if isinstance(parsed, dict) else []

            normalized = []
            for inst in raw_instances:
                norm = normalize_single_instance(inst, args.author_id, theme, doc_id)
                if norm:
                    normalized.append(norm)

            write_json(parsed_path, {"instances": normalized})
            all_instances.extend(normalized)
            print(f"  [DONE] instances={len(normalized)}")

            if args.request_interval > 0:
                time.sleep(args.request_interval)

        except Exception as exc:
            failed_docs.append({
                "filename": row.get("filename"),
                "error": str(exc),
            })
            print(f"  [FAILED] {type(exc).__name__}: {exc}")

    # Save aggregated output
    write_json(output_dir / "single_doc_instances.json", {"instances": all_instances})
    write_json(output_dir / "single_doc_failed.json", {"failed": failed_docs})

    print(f"\nDone. Total instances: {len(all_instances)}, Failed docs: {len(failed_docs)}")


if __name__ == "__main__":
    main()
