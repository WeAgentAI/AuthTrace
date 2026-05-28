#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 1: Document Filtering

LLM-based initial document selection for AuthTrace corpus construction.

This step uses an LLM (Qwen3.5-397B-A17B in the paper) to classify each document
in an author's collection, determining whether it is suitable for author-grounded
QA benchmark construction.

Selection criteria (from the paper, Section A.1):
- Retain nonfiction prose where the author's own viewpoint is dominant
- Remove fiction, poetry, drama, pure translation, folklore retelling
- Remove purely archival/index/catalog material
- Remove documents shorter than 800 Chinese characters

Usage:
    python step1_document_filter.py \
        --author_dir /path/to/author/txt_files \
        --output_dir /path/to/output \
        --author_name luxun
"""

import os
import re
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import Counter

from llm_client import create_llm_client, generate_with_retries, safe_json_loads


# =========================
# Configuration
# =========================

MAX_JUDGE_CHARS = 24000
HEAD_CHARS = 10000
MID_CHARS = 6000
TAIL_CHARS = 8000


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def collect_txt_files(author_dir: str) -> List[Path]:
    root = Path(author_dir)
    return sorted(p for p in root.rglob("*.txt") if p.is_file())


def light_remove_web_garbage(text: str) -> str:
    """Remove common web navigation artifacts from scraped text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    bad_lines = {"上一篇", "下一篇", "回主页", "目录", "版权", "版权信息"}

    kept = []
    for line in text.split("\n"):
        s = line.strip()
        if s in bad_lines:
            continue
        kept.append(line)

    text = "\n".join(kept)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def truncate_for_judge(text: str, max_chars: int = MAX_JUDGE_CHARS) -> str:
    """Truncate long documents for LLM classification, preserving head/mid/tail."""
    if len(text) <= max_chars:
        return text

    head = text[:HEAD_CHARS]
    mid_start = max(0, len(text) // 2 - MID_CHARS // 2)
    mid = text[mid_start: mid_start + MID_CHARS]
    tail = text[-TAIL_CHARS:]

    return (
        head
        + "\n\n[……中间部分截断，仅供初步筛选……]\n\n"
        + mid
        + "\n\n[……后半部分截断，仅供初步筛选……]\n\n"
        + tail
    )


def normalize_model_result(
    parsed: Optional[Dict[str, Any]],
    filename: str,
) -> Dict[str, Any]:
    """Normalize LLM classification output into a consistent format."""
    if parsed is None:
        return {
            "filename": filename,
            "keep": False,
            "genre_label": "其他",
            "qa_suitability": "low",
            "reason": "模型输出无法解析",
        }

    keep = parsed.get("keep", False)
    if isinstance(keep, str):
        keep = keep.strip().lower() in {"true", "yes", "1", "keep", "保留"}
    else:
        keep = bool(keep)

    genre_label = str(parsed.get("genre_label", "其他")).strip() or "其他"
    qa_suitability = str(parsed.get("qa_suitability", "low")).strip().lower()

    if qa_suitability not in {"high", "medium", "low"}:
        qa_suitability = "low"

    reason = str(parsed.get("reason", "")).strip() or "无理由"

    return {
        "filename": str(parsed.get("filename", filename)).strip() or filename,
        "keep": keep,
        "genre_label": genre_label,
        "qa_suitability": qa_suitability,
        "reason": reason[:120],
    }


def build_prompt(author_name: str, filename: str, text: str) -> str:
    """
    Build the document classification prompt.

    This prompt implements the corpus filtering criteria described in
    Appendix A.1 of the paper: retain nonfiction prose where the author's
    own viewpoint occupies the dominant share.
    """
    return f"""你在做 AuthTrace 作者语料问答 benchmark 的初步语料筛选。

当前作者：
{author_name}

任务目标：
从已经清洗成 txt 的作者作品中，筛出适合后续做 author-grounded QA / evidence construction 的文本。
我们关心的是：文本是否能支持围绕作者本人观点、态度、判断、经验、主题关注、表达演化的问答。

优先保留：
- 杂文、散文、随笔、评论、文论、文化评论、社会评论
- 序跋、书信、演讲、日记
- 回忆、纪念、自述类文章
- 游记、生活记事中明显带有作者观察、评价、判断的文本
- 以作者直接论述、评论、回忆、议论、文化批评为主的文本

优先排除：
- 小说、诗歌、戏剧、纯翻译
- 神话、寓言、民间故事、外国文学改写
- 纯古籍考据、资料整理、年表、索引、目录、附录
- 启事、题词、广告式文字
- 过短且缺乏可问答内容的文本
- 主要是虚构叙事、人物对白或故事情节推进的文本

判断原则：
1. 不要求必须是第一人称。
2. 只要文本明显体现作者主体立场、评价、判断、论述，就倾向保留。
3. 游记、回忆、书信、序跋如果包含作者观察和态度，也可以保留。
4. 小说、寓言、神话改写、虚构叙事，即使蕴含作者立场，也统一排除。
5. 这是初步筛选，宁可保留 medium，再给后续人工或二次模型筛。
6. 请基于"是否适合做作者问答语料"判断，而不是只看传统文类名称。
7. 输出必须是严格 JSON，不要输出任何额外解释。

输出格式：
{{
  "filename": "...",
  "keep": true,
  "genre_label": "杂文/散文/随笔/评论/文论/序跋/书信/演讲/日记/回忆/游记/小说/诗歌/戏剧/翻译/考据/资料/其他",
  "qa_suitability": "high/medium/low",
  "reason": "简短中文理由，不超过50字"
}}

文件名：
{filename}

全文：
{text}
"""


def classify_one(
    path: Path,
    author_dir: Path,
    author_name: str,
    client: Any,
) -> Dict[str, Any]:
    """Classify a single document using the LLM."""
    raw_text = read_txt(str(path))
    clean_for_judge = light_remove_web_garbage(raw_text)
    judge_text = truncate_for_judge(clean_for_judge)

    relative_path = str(path.relative_to(author_dir))
    prompt = build_prompt(author_name, path.name, judge_text)

    raw_output = generate_with_retries(client, prompt)
    parsed = safe_json_loads(raw_output)

    result = normalize_model_result(parsed, path.name)
    result["filepath"] = str(path)
    result["relative_path"] = relative_path
    result["author_name"] = author_name
    result["raw_len"] = len(raw_text)
    result["judge_len"] = len(clean_for_judge)

    return result


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 1: LLM-based document filtering for AuthTrace corpus."
    )

    parser.add_argument("--author_dir", required=True,
                        help="Root directory of author's txt files (recursive scan).")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for results.")
    parser.add_argument("--author_name", required=True,
                        help="Author name used as output prefix (e.g., luxun).")
    parser.add_argument("--sleep", type=float, default=0.1,
                        help="Sleep seconds between LLM calls.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Process only first N files (for debugging).")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip files already processed in results JSONL.")
    # LLM configuration
    parser.add_argument("--llm_base_url", default=None,
                        help="LLM API base URL (overrides LLM_BASE_URL env var).")
    parser.add_argument("--llm_model", default=None,
                        help="LLM model name (overrides LLM_MODEL env var).")
    parser.add_argument("--llm_api_key", default=None,
                        help="LLM API key (overrides LLM_API_KEY env var).")

    return parser.parse_args()


def main():
    args = parse_args()

    author_dir = Path(args.author_dir)
    if not author_dir.exists():
        raise FileNotFoundError(f"author_dir does not exist: {author_dir}")

    os.makedirs(args.output_dir, exist_ok=True)

    # Initialize LLM client
    llm_config = {
        "temperature": 0.0,
        "max_tokens": 512,
    }
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_config["model_name"] = args.llm_model
    if args.llm_api_key:
        llm_config["api_key"] = args.llm_api_key

    client = create_llm_client(llm_config)

    files = collect_txt_files(args.author_dir)
    if args.limit is not None:
        files = files[:args.limit]

    print(f"AUTHOR_NAME = {args.author_name}")
    print(f"AUTHOR_DIR  = {args.author_dir}")
    print(f"OUTPUT_DIR  = {args.output_dir}")
    print(f"Found txt files: {len(files)}")

    # Output paths
    prefix = args.author_name
    results_jsonl = os.path.join(args.output_dir, f"{prefix}_selection_results.jsonl")
    all_results_json = os.path.join(args.output_dir, f"{prefix}_selection_results.json")
    summary_json = os.path.join(args.output_dir, f"{prefix}_summary.json")

    all_results: List[Dict[str, Any]] = []
    error_count = 0
    processed_paths = set()

    # Resume from existing results if requested
    if args.skip_existing and os.path.exists(results_jsonl):
        with open(results_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        row = json.loads(line)
                        all_results.append(row)
                        if row.get("relative_path"):
                            processed_paths.add(row["relative_path"])
                    except Exception:
                        pass
        print(f"Loaded existing results: {len(all_results)}")

    jsonl_mode = "a" if args.skip_existing and os.path.exists(results_jsonl) else "w"

    with open(results_jsonl, jsonl_mode, encoding="utf-8") as f_jsonl:
        for i, path in enumerate(files, start=1):
            relative_path = str(path.relative_to(author_dir))

            if relative_path in processed_paths:
                print(f"[{i}/{len(files)}] SKIP {relative_path}")
                continue

            try:
                result = classify_one(path, author_dir, args.author_name, client)
                all_results.append(result)
                f_jsonl.write(json.dumps(result, ensure_ascii=False) + "\n")
                f_jsonl.flush()

                status = "KEEP" if result.get("keep") else "REJECT"
                print(
                    f"[{i}/{len(files)}] {status} {relative_path} | "
                    f"{result.get('genre_label')} | {result.get('qa_suitability')}"
                )
                time.sleep(args.sleep)

            except Exception as e:
                error_count += 1
                err = {
                    "filename": path.name,
                    "filepath": str(path),
                    "relative_path": relative_path,
                    "author_name": args.author_name,
                    "keep": False,
                    "genre_label": "其他",
                    "qa_suitability": "low",
                    "reason": f"Error: {type(e).__name__}: {e}",
                }
                all_results.append(err)
                f_jsonl.write(json.dumps(err, ensure_ascii=False) + "\n")
                f_jsonl.flush()
                print(f"[{i}/{len(files)}] ERROR {relative_path} | {e}")

    # Save results
    selected = [r for r in all_results if r.get("keep")]
    rejected = [r for r in all_results if not r.get("keep")]

    with open(all_results_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    genre_counter = Counter(r.get("genre_label", "其他") for r in all_results)
    summary = {
        "total_files": len(files),
        "selected": len(selected),
        "rejected": len(rejected),
        "errors": error_count,
        "keep_rate": len(selected) / len(files) if files else 0.0,
        "genre_counts": dict(genre_counter),
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Selected: {len(selected)}, Rejected: {len(rejected)}, Errors: {error_count}")


if __name__ == "__main__":
    main()
