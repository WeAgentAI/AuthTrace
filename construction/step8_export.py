#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 8: Final Dataset Export

Export the final AuthTrace benchmark dataset organized by author.

From the paper (Section 4 / Appendix A.5):
- Final filtering: query validity, evidence-answer support, quote-document consistency.
- Each accepted instance contains: query, task_type, fan_in, gold_source_docs,
  gold_evidence_units, gold_claim_units, reference_answer.
- Output: 2,099 instances (1,285 single-doc, 552 low multi-doc, 262 high multi-doc).

Usage:
    python step8_export.py \
        --input_path /path/to/aggregated/authortrace_dataset.json \
        --output_dir /path/to/final_export
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


AUTHOR_NAME_MAP = {
    "luxun": "Lu Xun",
    "zhouzuoren": "Zhou Zuoren",
    "zhuziqing": "Zhu Ziqing",
    "xiaohong": "Xiao Hong",
    "yudafu": "Yu Dafu",
}

AUTHOR_ORDER = ["luxun", "zhouzuoren", "zhuziqing", "xiaohong", "yudafu"]


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, items: List[Dict[str, Any]]):
    """Write items as JSONL (one JSON object per line)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def clean_instance_for_export(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean an instance for final export, keeping only the fields
    defined in the annotation schema (Appendix C of the paper).
    """
    fan_in = str(item.get("fan_in", "1"))

    # Determine task_type
    task_type = item.get("task_type", "")
    if fan_in == "1":
        task_type = "local_grounding"

    return {
        "instance_id": item.get("instance_id", ""),
        "author_id": item.get("author_id", ""),
        "query": item.get("query", ""),
        "task_type": task_type,
        "fan_in": int(fan_in) if fan_in.isdigit() else 1,
        "gold_source_docs": item.get("gold_source_docs", []),
        "gold_evidence_units": item.get("gold_evidence_units", []),
        "gold_claim_units": item.get("gold_claim_units", []),
        "reference_answer": item.get("reference_answer", ""),
    }


def categorize_fan_in(fan_in: int) -> str:
    """Categorize fan-in into paper's three groups."""
    if fan_in == 1:
        return "single_doc"
    elif fan_in == 2:
        return "low_multi_doc"
    else:
        return "high_multi_doc"


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 8: Export final AuthTrace benchmark dataset."
    )
    p.add_argument("--input_path", required=True,
                   help="Aggregated dataset JSON from Step 7.")
    p.add_argument("--output_dir", required=True,
                   help="Output directory for final export.")
    p.add_argument("--dataset_name", default="AuthTrace")
    p.add_argument("--version", default="v1")
    return p.parse_args()


def main():
    args = parse_args()

    input_path = Path(args.input_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = read_json(input_path)

    # Collect all instances
    all_instances = []
    if isinstance(data, dict) and "authors" in data:
        for author_block in data["authors"]:
            for item in author_block.get("instances", []):
                all_instances.append(item)
    elif isinstance(data, list):
        all_instances = data
    else:
        raise ValueError("Unsupported input format.")

    # Clean for export
    cleaned = [clean_instance_for_export(item) for item in all_instances]

    # Organize by author
    by_author = defaultdict(list)
    for item in cleaned:
        by_author[item["author_id"]].append(item)

    # Export as single JSONL file (main output format)
    write_jsonl(out_dir / "authtrace.jsonl", cleaned)

    # Export per-author files
    by_author_dir = out_dir / "by_author"
    by_author_dir.mkdir(exist_ok=True)
    for author_id in sorted(by_author.keys()):
        write_jsonl(by_author_dir / f"{author_id}.jsonl", by_author[author_id])

    # Statistics
    fanin_counter = Counter(item["fan_in"] for item in cleaned)
    task_counter = Counter(item["task_type"] for item in cleaned)
    category_counter = Counter(
        categorize_fan_in(item["fan_in"]) for item in cleaned
    )
    author_counter = Counter(item["author_id"] for item in cleaned)

    stats = {
        "dataset_name": args.dataset_name,
        "version": args.version,
        "total_instances": len(cleaned),
        "by_fan_in_category": {
            "single_doc (f=1)": category_counter.get("single_doc", 0),
            "low_multi_doc (f=2)": category_counter.get("low_multi_doc", 0),
            "high_multi_doc (f>=3)": category_counter.get("high_multi_doc", 0),
        },
        "by_task_type": dict(sorted(task_counter.items())),
        "by_fan_in": dict(sorted(fanin_counter.items())),
        "by_author": dict(sorted(author_counter.items())),
    }

    write_json(out_dir / "dataset_stats.json", stats)

    print(f"Step 8: Final Export")
    print(f"  Total instances: {len(cleaned)}")
    print(f"  Single-doc (f=1): {category_counter.get('single_doc', 0)}")
    print(f"  Low multi-doc (f=2): {category_counter.get('low_multi_doc', 0)}")
    print(f"  High multi-doc (f>=3): {category_counter.get('high_multi_doc', 0)}")
    print(f"\n  By author:")
    for aid in sorted(author_counter.keys()):
        print(f"    {aid}: {author_counter[aid]}")
    print(f"\n  Output: {out_dir / 'authtrace.jsonl'}")


if __name__ == "__main__":
    main()
