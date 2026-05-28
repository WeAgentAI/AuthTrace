#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 6: Multi-Document QA Instance Generation

Generate multi-document QA instances by sampling same-theme document groups.

From the paper (Appendix A.4):
- The sampler creates two types of same-theme groups:
  * Low-fan-in pass: groups of 5 input documents, targeting 2-3 doc evidence.
  * High-fan-in pass: groups of 8 input documents, targeting 5+ doc evidence.
- Default: 24 low-fan-in groups and 12 high-fan-in groups per theme.
- Up to 4 instances per low-fan-in group, 5 per high-fan-in group.
- Claude Opus 4.6 with temperature 0.2 and max 24000 tokens.
- Task types: thematic_synthesis, contrastive_reasoning, diachronic_evolution.

Usage:
    python step6_multi_doc_generation.py \
        --annotation_path /path/to/selected_annotations.json \
        --corpus_dir /path/to/corpus \
        --output_dir /path/to/output \
        --author_id luxun \
        --theme "文学与写作"
"""

import argparse
import json
import math
import random
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from llm_client import create_llm_client, generate_with_retries, try_parse_json


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 6: Multi-document QA generation for AuthTrace."
    )
    p.add_argument("--annotation_path", required=True)
    p.add_argument("--corpus_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--author_id", required=True)
    p.add_argument("--theme", required=True,
                   help="Theme to generate multi-doc instances for.")

    # Sampling parameters (paper defaults)
    p.add_argument("--small_input_docs", type=int, default=5,
                   help="Documents per low-fan-in group (default: 5).")
    p.add_argument("--large_input_docs", type=int, default=8,
                   help="Documents per high-fan-in group (default: 8).")
    p.add_argument("--small_num_groups", type=int, default=24,
                   help="Number of low-fan-in groups (default: 24).")
    p.add_argument("--large_num_groups", type=int, default=12,
                   help="Number of high-fan-in groups (default: 12).")
    p.add_argument("--small_instances_per_group", type=int, default=4,
                   help="Instances per low-fan-in group (default: 4).")
    p.add_argument("--large_instances_per_group", type=int, default=5,
                   help="Instances per high-fan-in group (default: 5).")
    p.add_argument("--random_seed", type=int, default=42)

    # LLM settings
    p.add_argument("--llm_base_url", default=None)
    p.add_argument("--llm_model", default=None)
    p.add_argument("--llm_api_key", default=None)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--max_tokens", type=int, default=24000)

    # Execution
    p.add_argument("--sleep_between_calls", type=int, default=8)
    p.add_argument("--include_secondary_theme", action="store_true")

    return p.parse_args()


# =========================
# Multi-doc prompt
# =========================

def build_multi_doc_system_prompt(mode: str) -> str:
    if mode == "small":
        mode_block = """
====================
本轮约束：low fan-in
====================
本轮输入多篇文章，但你应优先生成实际依赖 2-3 篇文章共同支撑的实例。
如果一个问题需要 4 篇或 5 篇以上文章才能成立，不要在本轮生成。
"""
    else:  # large
        mode_block = """
====================
本轮约束：high fan-in
====================
本轮输入多篇文章，你应优先生成实际依赖 5-6 篇及以上文章共同支撑的实例。
如果一个问题实际上只依赖 5 篇文章以下即可回答，不要在本轮生成。
"""

    return f"""你是一名极其严格的中文文学 benchmark 标注员。

你的任务是：基于同一主题下的多篇文章全文，直接生成符合标注格式的多文档实例。
你的目标是构造可用于 benchmark 的高质量跨文档实例，并且输出必须直接符合 instance schema。

====================
一、任务性质
====================
这是 Cross-Document Construction 场景。

你生成的每个实例必须属于以下三类之一：
1. thematic_synthesis — 围绕同一主题整合多篇文章的信息，形成归纳性的回答。
2. contrastive_reasoning — 围绕两个或多个对象、案例或处理方式组织证据，形成比较结构。
3. diachronic_evolution — 只有在文本中确实存在可描述的阶段差异和时间变化时才允许生成。

其中 thematic_synthesis 和 contrastive_reasoning 的数量尽量相等。

====================
二、题目要求
====================
关于信息隔离：
1. query 中严禁出现任何文章标题、篇名、篇目代称、标题谐音、标题缩写。
2. query 中一律使用"作者"来称呼作者，不要出现作者名字。
3. query 不要写成"这些文章中""上述几篇文章里"等显式范围提示，而要通过内容层面的细节组合隐式限定。

关于多文档依赖：
4. 每个实例都必须真正依赖多篇文章共同支撑；不能由任意单篇独立完成回答。如果一个问题只是看起来像综合题但实际上单篇就能答完，则不要生成。

关于问题边界与可验证性：
5. 不要生成过大、过泛的问题（如"作者如何看待某一大主题""作者的一贯态度是什么"），除非 query 已通过低歧义的跨文细节组合被明显收紧。
6. query 应优先围绕多篇文章中可直接定位的具体现象、例子、说法或判断来提问，而不是要求回答者自行建立宏大的解释框架。
7. 问题的答案应当让不同标注员在阅读证据后较容易判断对错；如果答案需要较多文学阐释、价值判断或自由发挥，就不要生成。
8. 谨慎使用"为何必然""根本原因""本质上""思想逻辑""整体观念"等表述，除非证据中有非常直接的支撑。

关于问题形式：
9. 每个 query 只能包含一个主要问题，题干应尽可能精炼。
10. query 中的细节应主要用于限定问题边界，而不是提前给出完整答案结构。
{mode_block}
====================
三、证据与答案要求
====================
11. gold_evidence_units 必须直接摘录原文，不得改写。每个元素格式为：
    {{"doc_id": "...", "text": "..."}}
12. 证据必须分布在实际需要支撑该问题的多篇文章上，不能只集中在单篇。
13. gold_claim_units 必须写成"参考答案应覆盖的核心结论单元"，要清楚、可验证，体现跨文归纳、比较或演化结构。应尽量对应原文中可核验的信息点，不要写成过度抽象的解释标签。
14. reference_answer 必须紧凑、明确，只做证据内归纳，不要加入证据无法稳定支撑的文学评论式升华。
15. task_type 必须严格使用枚举值：thematic_synthesis / contrastive_reasoning / diachronic_evolution。

====================
四、输出格式要求
====================
直接输出以下格式的 JSON：
{{
  "instances": [
    {{
      "query": "...",
      "task_type": "thematic_synthesis / contrastive_reasoning / diachronic_evolution",
      "gold_evidence_units": [
        {{"doc_id": "...", "text": "..."}}
      ],
      "gold_claim_units": ["...", "..."],
      "reference_answer": "..."
    }}
  ]
}}

注意：
- 不要输出任何解释文字，不要输出 Markdown，不要加代码围栏。
- 如果题目边界不够稳，就不要生成。宁缺毋滥。
"""


def build_multi_doc_user_prompt(
    author_id: str,
    theme: str,
    docs: List[Dict[str, str]],
    mode: str,
    target_instances: int,
) -> str:
    blocks = []
    allowed_doc_ids = []

    for i, d in enumerate(docs, start=1):
        allowed_doc_ids.append(d["doc_id"])
        blocks.append(
            f"## 文章 {i}\n"
            f"doc_id: {d['doc_id']}\n"
            f"doc_title（仅供你内部识别，绝对不得出现在 query 中）: {d['doc_title']}\n"
            f"全文：\n{d['article_text']}\n"
        )

    joined = "\n\n".join(blocks)
    allowed_ids_text = ", ".join(allowed_doc_ids)

    if mode == "small":
        mode_line = "本轮是 small fan-in 轮次，请优先生成实际依赖 2-3 篇文章共同支撑的实例。"
    else:
        mode_line = "本轮是 large fan-in 轮次，请优先生成实际依赖 5-6 篇以上文章共同支撑的实例。"

    return f"""请基于下面同一主题下的多篇文章全文，生成符合 AuthTrace 格式的多文档实例。

已知元信息如下（仅供你理解任务，不需要你在输出中重复这些字段）：
- author_id: {author_id}
- theme: {theme}
- 本次允许使用的 doc_id 仅限于：{allowed_ids_text}

{mode_line}

请特别注意：
1. 所有 gold_evidence_units 的 doc_id 必须只能从上述允许列表中选择。
2. 每个实例都必须真正依赖多篇文章共同支撑。
3. 你必须为每个实例输出 task_type，且只能使用：
   - thematic_synthesis
   - contrastive_reasoning
   - diachronic_evolution
4. query 中不得出现标题信息，不得出现显式范围提示。
5. query 中一律用"作者"称呼本文作者，不要出现作者名字。
6. gold_evidence_units 必须直接摘录原文。
7. gold_claim_units 必须是回答应覆盖的核心结论单元。
8. reference_answer 必须是由这些证据支撑的紧凑标准答案。
9. 请优先生成答案边界清楚、可由证据直接核验的问题；不要生成需要大量主观阐释的问题。
10. reference_answer 不要过度发挥，只总结 gold_evidence_units 能稳定支持的内容。

建议生成数量：最多 {target_instances} 个实例。

输入文章如下：
{joined}

请只输出 JSON。
"""


# =========================
# Data loading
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


def filter_for_theme(
    rows: List[Dict[str, Any]],
    theme: str,
    include_secondary: bool = False,
) -> List[Dict[str, Any]]:
    """Filter candidate articles for a specific theme."""
    out = []
    for row in rows:
        if not row.get("keep_for_benchmark"):
            continue
        if int(row.get("theme_focus_score", 0) or 0) < 5:
            continue
        if int(row.get("qa_suitability_score", 0) or 0) < 5:
            continue

        hit = row.get("primary_theme") == theme
        if include_secondary and theme in (row.get("secondary_themes") or []):
            hit = True
        if hit:
            out.append(row)

    return sorted(out, key=lambda x: (
        -int(x.get("qa_suitability_score", 0) or 0),
        x.get("filename", ""),
    ))


def build_doc_records(rows: List[Dict[str, Any]], corpus_dir: str) -> List[Dict[str, Any]]:
    """Build document records with loaded text."""
    docs = []
    for row in rows:
        filename = str(row.get("filename", "")).strip()
        filepath = str(row.get("filepath", "")).strip()

        path = None
        if filepath and Path(filepath).exists():
            path = Path(filepath)
        elif filename:
            p = Path(corpus_dir) / filename
            if p.exists():
                path = p

        if path is None:
            continue

        docs.append({
            "doc_id": Path(filename).stem,
            "doc_title": Path(filename).stem,
            "filename": filename,
            "article_text": path.read_text(encoding="utf-8"),
        })

    return docs


def sample_groups(
    docs: List[Dict[str, Any]],
    num_groups: int,
    group_size: int,
    rng: random.Random,
) -> List[List[Dict[str, Any]]]:
    """Sample non-duplicate document groups."""
    if len(docs) < group_size:
        return []

    max_possible = math.comb(len(docs), group_size)
    target = min(num_groups, max_possible)

    groups = []
    seen = set()

    for _ in range(target * 100):
        if len(groups) >= target:
            break

        group = rng.sample(docs, group_size)
        sig = tuple(sorted(d["doc_id"] for d in group))

        if sig not in seen:
            seen.add(sig)
            groups.append(group)

    return groups


def normalize_multi_instance(
    instance: Dict[str, Any],
    author_id: str,
    theme: str,
    allowed_doc_ids: List[str],
    mode: str,
) -> Optional[Dict[str, Any]]:
    """Normalize a multi-doc instance, computing real fan-in."""
    query = str(instance.get("query", "")).strip()
    task_type = str(instance.get("task_type", "")).strip()
    reference_answer = str(instance.get("reference_answer", "")).strip()

    if not query or not reference_answer:
        return None

    # Validate task type
    if task_type not in {"thematic_synthesis", "contrastive_reasoning", "diachronic_evolution"}:
        task_type = "thematic_synthesis"

    # Normalize evidence
    raw_evidence = instance.get("gold_evidence_units", [])
    if not isinstance(raw_evidence, list):
        return None

    evidence = []
    seen = set()
    for item in raw_evidence:
        if not isinstance(item, dict):
            continue
        doc_id = str(item.get("doc_id", "")).strip()
        text = str(item.get("text", "")).strip()
        if doc_id in allowed_doc_ids and text:
            key = (doc_id, text)
            if key not in seen:
                seen.add(key)
                evidence.append({"doc_id": doc_id, "text": text})

    if not evidence:
        return None

    # Compute real fan-in
    source_docs = list(dict.fromkeys(ev["doc_id"] for ev in evidence))
    if len(source_docs) < 2:
        return None  # Not truly multi-doc

    # Normalize claims
    claims = [str(x).strip() for x in instance.get("gold_claim_units", []) if str(x).strip()]
    if not claims:
        return None

    return {
        "author_id": author_id,
        "query": query,
        "task_type": task_type,
        "fan_in": str(len(source_docs)),
        "generation_mode": mode,
        "theme": theme,
        "gold_source_docs": source_docs,
        "gold_evidence_units": evidence,
        "gold_claim_units": claims,
        "reference_answer": reference_answer,
    }


def main():
    args = parse_args()
    rng = random.Random(args.random_seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load candidates for this theme
    rows = load_annotations(args.annotation_path)
    candidates = filter_for_theme(rows, args.theme, args.include_secondary_theme)
    docs = build_doc_records(candidates, args.corpus_dir)

    print(f"Step 6: Multi-Doc QA Generation")
    print(f"  author_id: {args.author_id}")
    print(f"  theme: {args.theme}")
    print(f"  candidate docs: {len(docs)}")

    if len(docs) < args.small_input_docs:
        print(f"  [SKIP] Not enough docs (need {args.small_input_docs}, have {len(docs)})")
        return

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

    # Run both passes
    for mode, group_size, num_groups, instances_per_group in [
        ("small", args.small_input_docs, args.small_num_groups, args.small_instances_per_group),
        ("large", args.large_input_docs, args.large_num_groups, args.large_instances_per_group),
    ]:
        if len(docs) < group_size:
            print(f"  [{mode}] Skipping - not enough docs")
            continue

        groups = sample_groups(docs, num_groups, group_size, rng)
        print(f"  [{mode}] groups={len(groups)}")

        for gi, group in enumerate(groups, start=1):
            allowed_ids = [d["doc_id"] for d in group]
            print(f"  [{mode} {gi}/{len(groups)}] docs={allowed_ids}")

            try:
                raw_text = generate_with_retries(
                    client,
                    prompt=build_multi_doc_user_prompt(
                        author_id=args.author_id,
                        theme=args.theme,
                        docs=group,
                        mode=mode,
                        target_instances=instances_per_group,
                    ),
                    system_prompt=build_multi_doc_system_prompt(mode),
                    max_retries=8,
                    retry_base_seconds=20,
                )

                parsed = try_parse_json(raw_text)
                raw_instances = parsed.get("instances", []) if isinstance(parsed, dict) else []

                for inst in raw_instances:
                    norm = normalize_multi_instance(
                        inst, args.author_id, args.theme, allowed_ids, mode
                    )
                    if norm:
                        all_instances.append(norm)

                print(f"    accepted: {sum(1 for inst in raw_instances if normalize_multi_instance(inst, args.author_id, args.theme, allowed_ids, mode))}")

                if args.sleep_between_calls > 0:
                    time.sleep(args.sleep_between_calls)

            except Exception as exc:
                print(f"    [ERROR] {type(exc).__name__}: {exc}")

    # Save
    write_json(output_dir / "multi_doc_instances.json", {
        "author_id": args.author_id,
        "theme": args.theme,
        "total_instances": len(all_instances),
        "instances": all_instances,
    })

    fanin_counter = Counter(x["fan_in"] for x in all_instances)
    print(f"\nDone. Total instances: {len(all_instances)}")
    print(f"  Fan-in distribution: {dict(fanin_counter)}")


if __name__ == "__main__":
    main()
