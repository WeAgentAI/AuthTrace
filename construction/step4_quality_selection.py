#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 4: Quality-based Final Selection

Apply quality thresholds to theme-annotated documents to produce the final
candidate pool for QA generation.

From the paper (Appendix A.3 / A.4):
- Candidate articles are filtered by keep flag, minimum theme-focus score of 5,
  and minimum QA-suitability score of 5.
- Optional per-theme caps prevent over-representation of any single theme.

Usage:
    python step4_quality_selection.py \
        --annotation_path /path/to/theme_annotations.json \
        --output_dir /path/to/output \
        --output_prefix luxun \
        --keep_only \
        --min_theme_focus 5 \
        --min_qa_score 5
"""

import os
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional


def read_json_or_jsonl(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if p.suffix == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("items"), list):
        return data["items"]
    raise ValueError("Unsupported annotation file format.")


def write_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def parse_csv_set(x: Optional[str]) -> Optional[set]:
    if x is None:
        return None
    x = x.strip()
    if not x:
        return None
    return {a.strip() for a in x.split(",") if a.strip()}


def row_passes(
    row: Dict[str, Any],
    keep_only: bool,
    min_theme_focus: int,
    min_qa_score: int,
    min_author_voice: Optional[float],
    min_len: int,
) -> tuple:
    """Check if a document passes quality thresholds."""
    if keep_only and not bool(row.get("keep_for_benchmark", False)):
        return False, "not_keep_for_benchmark"

    if int(row.get("theme_focus_score", 0) or 0) < min_theme_focus:
        return False, "low_theme_focus"

    if int(row.get("qa_suitability_score", 0) or 0) < min_qa_score:
        return False, "low_qa_suitability"

    if min_author_voice is not None:
        voice = float(row.get("author_voice_score", 1.0) or 1.0)
        if voice < min_author_voice:
            return False, "low_author_voice"

    raw_len = int(row.get("raw_len", 0) or 0)
    if raw_len < min_len:
        return False, "too_short"

    return True, "pass"


def cap_by_theme(
    rows: List[Dict[str, Any]],
    max_per_theme: Optional[int],
) -> tuple:
    """Optionally cap the number of documents per theme."""
    if max_per_theme is None:
        return rows, []

    grouped = defaultdict(list)
    for r in rows:
        grouped[str(r.get("primary_theme", "其他"))].append(r)

    kept = []
    dropped = []

    for theme, items in grouped.items():
        items.sort(
            key=lambda r: (
                -int(r.get("qa_suitability_score", 0) or 0),
                -int(r.get("theme_focus_score", 0) or 0),
                -int(r.get("raw_len", 0) or 0),
            )
        )
        kept.extend(items[:max_per_theme])
        dropped.extend(items[max_per_theme:])

    return kept, dropped


def parse_args():
    p = argparse.ArgumentParser(
        description="Step 4: Quality-based final selection for QA generation."
    )
    p.add_argument("--annotation_path", required=True,
                   help="Theme annotation JSON/JSONL from Step 3.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--output_prefix", required=True)
    p.add_argument("--keep_only", action="store_true",
                   help="Only keep documents with keep_for_benchmark=true.")
    p.add_argument("--min_theme_focus", type=int, default=5,
                   help="Minimum theme focus score (default: 5, per paper).")
    p.add_argument("--min_qa_score", type=int, default=5,
                   help="Minimum QA suitability score (default: 5, per paper).")
    p.add_argument("--min_author_voice", type=float, default=None)
    p.add_argument("--min_len", type=int, default=0)
    p.add_argument("--max_per_theme", type=int, default=None,
                   help="Maximum documents per theme (optional cap).")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = read_json_or_jsonl(args.annotation_path)

    selected = []
    dropped = []

    for r in rows:
        ok, reason = row_passes(
            row=r,
            keep_only=args.keep_only,
            min_theme_focus=args.min_theme_focus,
            min_qa_score=args.min_qa_score,
            min_author_voice=args.min_author_voice,
            min_len=args.min_len,
        )
        if ok:
            selected.append(r)
        else:
            dropped.append({**r, "_drop_reason": reason})

    # Apply per-theme cap
    selected, capped = cap_by_theme(selected, args.max_per_theme)
    dropped.extend(capped)

    # Save
    selected_path = os.path.join(
        args.output_dir, f"{args.output_prefix}_selected_annotations.json"
    )
    write_json(selected_path, selected)

    stats = {
        "input_rows": len(rows),
        "selected": len(selected),
        "dropped": len(dropped),
        "theme_counts": dict(Counter(
            r.get("primary_theme", "其他") for r in selected
        )),
    }
    write_json(
        os.path.join(args.output_dir, f"{args.output_prefix}_step4_stats.json"),
        stats,
    )

    print(f"Step 4: Quality Selection")
    print(f"  Input: {len(rows)}")
    print(f"  Selected: {len(selected)}")
    print(f"  Dropped: {len(dropped)}")
    print(f"  Output: {selected_path}")


if __name__ == "__main__":
    main()
