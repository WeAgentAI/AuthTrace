#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 7: Aggregation

Merge single-document and multi-document QA instances from all authors into
unified per-author datasets.

From the paper (Appendix A.5):
- Generated outputs are parsed from JSON and normalized.
- Evidence units are accepted only when their doc_ids match allowed inputs.
- Duplicate evidence spans are removed.
- For single-doc: all evidence assigned to source article, fan_in = 1.
- For multi-doc: source docs inferred from evidence, instances with < 2 docs rejected.

Usage:
    python step7_aggregate.py \
        --single_dir /path/to/single_outputs \
        --multi_dir /path/to/multi_outputs \
        --output_dir /path/to/aggregated
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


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


def validate_instance(item: Dict[str, Any]) -> List[str]:
    """Validate an instance has all required fields."""
    errors = []
    if not item.get("author_id"):
        errors.append("missing_author_id")
    if not item.get("query"):
        errors.append("missing_query")
    if not item.get("reference_answer"):
        errors.append("missing_reference_answer")
    if not item.get("gold_evidence_units"):
        errors.append("missing_evidence")
    if not item.get("gold_claim_units"):
        errors.append("missing_claims")
    return errors


def dedup_key(item: Dict[str, Any]) -> Tuple:
    """Generate deduplication key."""
    docs = item.get("gold_source_docs", [])
    doc_key = tuple(sorted(docs)) if docs else ()
    return (
        item.get("author_id", ""),
        doc_key,
        item.get("query", ""),
    )


def load_single_instances(single_dir: Path) -> List[Dict[str, Any]]:
    """Load all single-doc instances from per-author directories."""
    instances = []

    for path in sorted(single_dir.glob("*/single_doc_instances.json")):
        author_id = path.parent.name
        data = read_json(path)
        items = data.get("instances", []) if isinstance(data, dict) else []

        for item in items:
            if isinstance(item, dict):
                item.setdefault("author_id", author_id)
                instances.append(item)

    return instances


def load_multi_instances(multi_dir: Path) -> List[Dict[str, Any]]:
    """Load all multi-doc instances from per-theme output files."""
    instances = []

    for path in sorted(multi_dir.glob("**/multi_doc_instances.json")):
        data = read_json(path)
        items = data.get("instances", []) if isinstance(data, dict) else []
        instances.extend([x for x in items if isinstance(x, dict)])

    return instances


def assign_instance_ids(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign unique instance IDs per author."""
    counters = Counter()

    items = sorted(items, key=lambda x: (
        x.get("author_id", ""),
        x.get("task_type", ""),
        x.get("query", ""),
    ))

    out = []
    for item in items:
        author_id = item["author_id"]
        counters[author_id] += 1
        instance_id = f"{author_id}_{counters[author_id]:06d}"
        out.append({"instance_id": instance_id, **item})

    return out


def build_stats(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build summary statistics."""
    by_task = Counter(x.get("task_type", "") for x in items)
    by_fanin = Counter(str(x.get("fan_in", "")) for x in items)

    unique_docs = set()
    for item in items:
        for doc in item.get("gold_source_docs", []):
            unique_docs.add((item.get("author_id"), doc))

    return {
        "total_instances": len(items),
        "unique_source_documents": len(unique_docs),
        "by_task_type": dict(sorted(by_task.items())),
        "by_fan_in": dict(sorted(by_fanin.items())),
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 7: Aggregate single-doc and multi-doc instances."
    )
    p.add_argument("--single_dir", required=True,
                   help="Directory containing per-author single-doc outputs.")
    p.add_argument("--multi_dir", required=True,
                   help="Directory containing multi-doc outputs.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dataset_name", default="AuthTrace")
    p.add_argument("--version", default="v1")
    return p.parse_args()


def main():
    args = parse_args()

    single_dir = Path(args.single_dir)
    multi_dir = Path(args.multi_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load instances
    single_items = load_single_instances(single_dir)
    multi_items = load_multi_instances(multi_dir)

    print(f"Step 7: Aggregation")
    print(f"  Single-doc instances loaded: {len(single_items)}")
    print(f"  Multi-doc instances loaded: {len(multi_items)}")

    all_items = single_items + multi_items

    # Validate
    valid = []
    invalid = []
    for item in all_items:
        errors = validate_instance(item)
        if errors:
            invalid.append({"errors": errors, "query": item.get("query", "")[:50]})
        else:
            valid.append(item)

    print(f"  Valid: {len(valid)}, Invalid: {len(invalid)}")

    # Deduplicate
    seen = set()
    deduped = []
    for item in valid:
        key = dedup_key(item)
        if key not in seen:
            seen.add(key)
            deduped.append(item)

    print(f"  After dedup: {len(deduped)}")

    # Assign IDs and organize by author
    final = assign_instance_ids(deduped)
    by_author = defaultdict(list)
    for item in final:
        by_author[item["author_id"]].append(item)

    # Save per-author files
    authors_dir = out_dir / "authors"
    authors_dir.mkdir(exist_ok=True)

    authors_payload = []
    for author_id in sorted(by_author.keys(), key=lambda x: (
        AUTHOR_ORDER.index(x) if x in AUTHOR_ORDER else 999, x
    )):
        items = by_author[author_id]
        stats = build_stats(items)
        payload = {
            "author_id": author_id,
            "author_name": AUTHOR_NAME_MAP.get(author_id, author_id),
            "total_instances": len(items),
            "stats": stats,
            "instances": items,
        }
        authors_payload.append(payload)
        write_json(authors_dir / f"{author_id}.dataset.json", payload)

    # Save global dataset
    global_stats = build_stats(final)
    dataset = {
        "dataset_name": args.dataset_name,
        "version": args.version,
        "total_authors": len(authors_payload),
        "total_instances": len(final),
        "global_stats": global_stats,
        "authors": authors_payload,
    }
    write_json(out_dir / "authortrace_dataset.json", dataset)

    print(f"\nDone.")
    print(f"  Total instances: {len(final)}")
    for ap in authors_payload:
        print(f"  {ap['author_id']}: {ap['total_instances']} instances")


if __name__ == "__main__":
    main()
