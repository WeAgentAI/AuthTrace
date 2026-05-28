#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 3: Theme Annotation

LLM-based theme labeling and quality scoring for filtered documents.

From the paper (Appendix A.2):
- Every retained article is labeled with a canonical theme from a fixed taxonomy
  of 11 themes (Table 3 in the paper).
- The same labeling pass assigns: theme scores, a primary theme, optional secondary
  themes, a theme-focus score, a QA-suitability score, and a keep flag.
- The primary theme is used for stratified single-document sampling and same-theme
  multi-document grouping.

Canonical theme taxonomy (11 themes):
  T1: Literary Theory and Writing
  T2: Language, Style, and Expression
  T3: Cultural and Social Critique
  T4: Politics, War, and Revolution
  T5: Memory and Biographical Appraisal
  T6: Intellectual Life and Authorship
  T7: Gender and Social Relations
  T8: Embodied Hardship and Survival
  T9: Emotion and Selfhood
  T10: Travel, Place, and Locality
  T11: Education and Youth

Usage:
    python step3_theme_annotation.py \
        --input_dir /path/to/selected_texts \
        --output_dir /path/to/output \
        --author_name luxun
"""

import os
import re
import csv
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional

from llm_client import create_llm_client, generate_with_retries, safe_json_loads


# =========================
# Canonical Theme Taxonomy (11 themes, matching paper Table 3)
# =========================

THEME_SCHEMA = [
    "文学理论与写作",       # T1: Literary Theory and Writing
    "语言、风格与表达",     # T2: Language, Style, and Expression
    "文化与社会批评",       # T3: Cultural and Social Critique
    "政治、战争与革命",     # T4: Politics, War, and Revolution
    "人物回忆与传记评价",   # T5: Memory and Biographical Appraisal
    "知识分子生活与写作身份", # T6: Intellectual Life and Authorship
    "性别与社会关系",       # T7: Gender and Social Relations
    "贫困、疾病与生存",     # T8: Embodied Hardship and Survival
    "情感与自我",           # T9: Emotion and Selfhood
    "旅行、地方与空间",     # T10: Travel, Place, and Locality
    "教育与青年",           # T11: Education and Youth
]

# English canonical names (for reference and final export)
CANONICAL_THEME_NAMES = {
    "文学理论与写作": "Literary Theory and Writing",
    "语言、风格与表达": "Language, Style, and Expression",
    "文化与社会批评": "Cultural and Social Critique",
    "政治、战争与革命": "Politics, War, and Revolution",
    "人物回忆与传记评价": "Memory and Biographical Appraisal",
    "知识分子生活与写作身份": "Intellectual Life and Authorship",
    "性别与社会关系": "Gender and Social Relations",
    "贫困、疾病与生存": "Embodied Hardship and Survival",
    "情感与自我": "Emotion and Selfhood",
    "旅行、地方与空间": "Travel, Place, and Locality",
    "教育与青年": "Education and Youth",
}


# =========================
# Thresholds
# =========================

MIN_LEN = 120
MAX_JUDGE_CHARS = 30000
MIN_AUTHOR_VOICE_SCORE = 0.6
MIN_THEME_FOCUS = 3
MIN_QA_SCORE = 3


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def truncate_text(text: str) -> str:
    """Truncate long text for LLM annotation."""
    if len(text) <= MAX_JUDGE_CHARS:
        return text

    head = text[:12000]
    mid_start = max(0, len(text) // 2 - 4000)
    mid = text[mid_start: mid_start + 8000]
    tail = text[-10000:]

    return head + "\n\n[……中间截断……]\n\n" + mid + "\n\n[……后半截断……]\n\n" + tail


def build_prompt(author_name: str, filename: str, text: str) -> str:
    """
    Build the theme annotation prompt.

    This prompt implements the annotation criteria from Appendix A.2:
    assign a primary theme from the fixed 11-theme canonical taxonomy,
    quality scores, and a keep flag.
    """
    themes = "\n".join(f"- {x}" for x in THEME_SCHEMA)
    theme_scores_template = ",\n    ".join([f'"{x}": 0' for x in THEME_SCHEMA])

    return f"""你在为 AuthTrace 作者语料问答 benchmark 做主题标注和二次筛选。

当前作者：{author_name}

目标：
保留适合回答"作者本人如何判断、如何回忆、如何表达、如何形成观点"的非虚构文本。
排除小说、诗歌、戏剧、纯翻译、资料整理、目录、年表、附录，以及作者本人声音很弱的文本。

特别规则：
如果文本大部分是摘抄、长引文、资料转述、读书笔记，作者自己的判断只占少量，则不适合核心 benchmark。
这类文本即使文体像随笔，也应该降低 author_voice_score。

author_voice_score 评分：
- 1.0：基本都是作者自己的叙述、判断、回忆、议论
- 0.6：有引用或转述，但作者自己的判断仍然是主干
- 0.2：大量摘抄、长引文、资料转述，作者只做少量点评

主题分类体系（11 个 canonical themes），只能从以下选择：
{themes}

评分规则：
- theme_focus_score: 0-5，主题是否集中清楚
- qa_suitability_score: 0-5，是否适合做作者语料问答
- keep_for_benchmark: 只有当文本是非虚构、作者声音足够强、主题清楚、问答价值高时才为 true

请输出严格 JSON，不要输出解释。

输出格式：
{{
  "filename": "{filename}",
  "author_name": "{author_name}",
  "is_nonfiction": true,
  "author_voice_score": 1.0,
  "is_reading_notes": false,
  "primary_theme": "从主题分类体系中选1个",
  "secondary_themes": ["从主题分类体系中选0-2个"],
  "theme_scores": {{
    {theme_scores_template}
  }},
  "theme_focus_score": 0,
  "qa_suitability_score": 0,
  "keep_for_benchmark": false,
  "reject_reason": [],
  "reason": "40-100字中文说明"
}}

文件名：
{filename}

全文：
{text}
"""


def normalize_result(
    author_name: str,
    filename: str,
    filepath: str,
    raw_len: int,
    parsed: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Normalize LLM theme annotation output."""
    if parsed is None:
        parsed = {}

    # Boolean fields
    is_nonfiction = bool(parsed.get("is_nonfiction", False))
    is_reading_notes = bool(parsed.get("is_reading_notes", False))

    # Author voice score
    try:
        author_voice_score = float(parsed.get("author_voice_score", 0.2))
    except Exception:
        author_voice_score = 0.2

    # Primary theme (must be in the 11 canonical themes)
    primary = parsed.get("primary_theme", "")
    if primary not in THEME_SCHEMA:
        # Try to find closest match
        primary = THEME_SCHEMA[0]  # default fallback

    # Secondary themes
    secondary = parsed.get("secondary_themes", [])
    if not isinstance(secondary, list):
        secondary = []
    secondary = [x for x in secondary if x in THEME_SCHEMA and x != primary][:2]

    # Theme scores (per canonical theme)
    theme_scores = {x: 0 for x in THEME_SCHEMA}
    if isinstance(parsed.get("theme_scores"), dict):
        for k, v in parsed["theme_scores"].items():
            if k in theme_scores:
                try:
                    theme_scores[k] = max(0, min(5, int(v)))
                except Exception:
                    pass

    # Numeric scores
    def clamp_int(x, lo=0, hi=5):
        try:
            return max(lo, min(hi, int(x)))
        except Exception:
            return 0

    theme_focus_score = clamp_int(parsed.get("theme_focus_score", 0))
    qa_suitability_score = clamp_int(parsed.get("qa_suitability_score", 0))

    # Rejection reasons
    reject_reason = []
    if raw_len < MIN_LEN:
        reject_reason.append("too_short")
    if not is_nonfiction:
        reject_reason.append("not_nonfiction")
    if author_voice_score < MIN_AUTHOR_VOICE_SCORE:
        reject_reason.append("low_author_voice")
    if is_reading_notes and author_voice_score < 1.0:
        reject_reason.append("reading_notes")
    if theme_focus_score < MIN_THEME_FOCUS:
        reject_reason.append("low_theme_focus")
    if qa_suitability_score < MIN_QA_SCORE:
        reject_reason.append("low_qa_value")

    # Keep decision
    keep = (
        is_nonfiction
        and raw_len >= MIN_LEN
        and author_voice_score >= MIN_AUTHOR_VOICE_SCORE
        and theme_focus_score >= MIN_THEME_FOCUS
        and qa_suitability_score >= MIN_QA_SCORE
        and not reject_reason
    )

    return {
        "filename": filename,
        "filepath": filepath,
        "author_name": author_name,
        "keep_for_benchmark": keep,
        "is_nonfiction": is_nonfiction,
        "author_voice_score": author_voice_score,
        "is_reading_notes": is_reading_notes,
        "primary_theme": primary,
        "secondary_themes": secondary,
        "theme_scores": theme_scores,
        "theme_focus_score": theme_focus_score,
        "qa_suitability_score": qa_suitability_score,
        "reject_reason": sorted(set(reject_reason)),
        "reason": str(parsed.get("reason", "")).strip(),
        "raw_len": raw_len,
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 3: LLM-based theme annotation for AuthTrace."
    )
    p.add_argument("--input_dir", required=True,
                   help="Directory of selected txt files from Step 2.")
    p.add_argument("--output_dir", required=True,
                   help="Output directory for annotations.")
    p.add_argument("--author_name", required=True,
                   help="Author identifier (e.g., luxun).")
    p.add_argument("--output_prefix", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sleep", type=float, default=0.1)
    # LLM configuration
    p.add_argument("--llm_base_url", default=None)
    p.add_argument("--llm_model", default=None)
    p.add_argument("--llm_api_key", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize LLM client
    llm_config = {"temperature": 0.0, "max_tokens": 1600}
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_config["model_name"] = args.llm_model
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key

    client = create_llm_client(llm_config)

    prefix = args.output_prefix or args.author_name
    results_jsonl = os.path.join(args.output_dir, f"{prefix}_theme_annotations.jsonl")
    results_json = os.path.join(args.output_dir, f"{prefix}_theme_annotations.json")

    files = sorted(Path(args.input_dir).glob("*.txt"))
    if args.limit:
        files = files[:args.limit]

    print(f"Step 3: Theme Annotation")
    print(f"  input_dir: {args.input_dir}")
    print(f"  author_name: {args.author_name}")
    print(f"  files: {len(files)}")

    rows = []
    kept = 0

    for i, path in enumerate(files, start=1):
        try:
            text = read_txt(str(path))
            prompt = build_prompt(args.author_name, path.name, truncate_text(text))
            raw_output = generate_with_retries(client, prompt)
            parsed = safe_json_loads(raw_output)

            row = normalize_result(
                author_name=args.author_name,
                filename=path.name,
                filepath=str(path),
                raw_len=len(text),
                parsed=parsed,
            )
            rows.append(row)

            status = "KEEP" if row["keep_for_benchmark"] else "DROP"
            if row["keep_for_benchmark"]:
                kept += 1

            print(
                f"[{i}/{len(files)}] {status} {path.name} | "
                f"theme={row['primary_theme']} | "
                f"focus={row['theme_focus_score']} | "
                f"qa={row['qa_suitability_score']}"
            )
            time.sleep(args.sleep)

        except Exception as e:
            print(f"[{i}/{len(files)}] ERROR {path.name} | {type(e).__name__}: {e}")

    # Save results
    with open(results_jsonl, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Total: {len(files)}, Kept: {kept}, Dropped: {len(files) - kept}")


if __name__ == "__main__":
    main()
