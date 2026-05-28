#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Step 2: Rule-based Document Selection

Apply deterministic filtering rules to the LLM classification results from Step 1.
This step enforces the minimum length threshold (800 Chinese characters) and genre
constraints described in the paper.

From the paper (Section 4 / Appendix A.1):
- Documents shorter than 800 Chinese characters are removed.
- Only documents marked keep=True by the LLM classifier are retained.
- Genre and QA suitability thresholds can be applied.

Usage:
    python step2_rule_selection.py \
        --author_dir /path/to/author/txt_files \
        --selection_results /path/to/step1_results.jsonl \
        --output_dir /path/to/output \
        --output_prefix luxun \
        --require_keep \
        --min_len 800
"""

import os
import re
import json
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from collections import Counter


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_csv_set(value: Optional[str]) -> Optional[set]:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return {x.strip() for x in value.split(",") if x.strip()}


def collect_txt_files(author_dir: str) -> Dict[str, List[Path]]:
    """Recursively collect all txt files, grouped by filename."""
    root = Path(author_dir)
    mapping: Dict[str, List[Path]] = {}
    for path in sorted(root.rglob("*.txt")):
        if path.is_file():
            mapping.setdefault(path.name, []).append(path)
    return mapping


def resolve_source_path(
    row: Dict[str, Any],
    author_dir: str,
    filename_map: Dict[str, List[Path]],
) -> Optional[Path]:
    """Resolve the actual file path from a step1 result row."""
    filepath = row.get("filepath")
    if filepath and os.path.exists(filepath):
        return Path(filepath)

    relative_path = row.get("relative_path")
    if relative_path:
        p = Path(author_dir) / relative_path
        if p.exists():
            return p

    filename = row.get("filename")
    if not filename:
        return None

    candidates = filename_map.get(filename, [])
    if len(candidates) == 1:
        return candidates[0]

    return None


def row_passes_rules(
    row: Dict[str, Any],
    text_len: int,
    require_keep: bool,
    keep_genres: Optional[set],
    exclude_genres: Optional[set],
    min_len: int,
    max_len: Optional[int],
) -> tuple:
    """Check whether a document passes rule-based filters."""
    if require_keep and not row.get("keep", False):
        return False, "step1_keep_false"

    genre = row.get("genre_label")

    if keep_genres is not None and genre not in keep_genres:
        return False, f"genre_not_in_keep({genre})"

    if exclude_genres is not None and genre in exclude_genres:
        return False, f"genre_excluded({genre})"

    if text_len < min_len:
        return False, f"too_short(<{min_len})"

    if max_len is not None and text_len > max_len:
        return False, f"too_long(>{max_len})"

    return True, "pass"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 2: Rule-based document selection from Step 1 results."
    )

    parser.add_argument("--author_dir", required=True,
                        help="Author txt root directory (recursive scan).")
    parser.add_argument("--selection_results", required=True,
                        help="Step 1 output JSONL file.")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for selected files.")
    parser.add_argument("--output_prefix", required=True,
                        help="Output file name prefix (e.g., luxun).")
    parser.add_argument("--keep_genres", default=None,
                        help="Comma-separated genres to keep.")
    parser.add_argument("--exclude_genres", default=None,
                        help="Comma-separated genres to exclude.")
    parser.add_argument("--min_len", type=int, default=800,
                        help="Minimum text length (default: 800 chars, per paper).")
    parser.add_argument("--max_len", type=int, default=None,
                        help="Maximum text length (optional).")
    parser.add_argument("--require_keep", action="store_true",
                        help="Require step1 keep=true.")
    parser.add_argument("--copy_mode", choices=["copy", "symlink"], default="copy",
                        help="How to output selected files.")

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    keep_genres = parse_csv_set(args.keep_genres)
    exclude_genres = parse_csv_set(args.exclude_genres)

    rows = read_jsonl(args.selection_results)
    filename_map = collect_txt_files(args.author_dir)

    kept_manifest = []
    dropped_manifest = []
    reason_counter = Counter()

    print(f"Step 2: Rule-based Selection")
    print(f"  Input rows: {len(rows)}")
    print(f"  require_keep: {args.require_keep}")
    print(f"  min_len: {args.min_len}")

    for i, row in enumerate(rows, start=1):
        filename = row.get("filename", "")
        src_path = resolve_source_path(row, args.author_dir, filename_map)

        if src_path is None:
            reason_counter["source_missing"] += 1
            dropped_manifest.append({"filename": filename, "reason": "source_missing"})
            continue

        try:
            raw = read_txt(str(src_path))
        except Exception:
            reason_counter["read_error"] += 1
            continue

        text_len = len(raw.strip())

        ok, reason = row_passes_rules(
            row=row,
            text_len=text_len,
            require_keep=args.require_keep,
            keep_genres=keep_genres,
            exclude_genres=exclude_genres,
            min_len=args.min_len,
            max_len=args.max_len,
        )

        reason_counter[reason] += 1

        if not ok:
            dropped_manifest.append({"filename": filename, "reason": reason})
            continue

        # Copy selected file to output
        dst_path = Path(args.output_dir) / src_path.name
        if args.copy_mode == "symlink":
            if dst_path.exists():
                dst_path.unlink()
            os.symlink(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)

        kept_manifest.append({
            "filename": filename,
            "src_path": str(src_path),
            "dst_path": str(dst_path),
            "text_len": text_len,
            "genre_label": row.get("genre_label"),
            "qa_suitability": row.get("qa_suitability"),
        })

    # Save outputs
    write_json(
        os.path.join(args.output_dir, f"{args.output_prefix}_manifest.json"),
        kept_manifest,
    )

    summary = {
        "total_input": len(rows),
        "selected": len(kept_manifest),
        "dropped": len(dropped_manifest),
        "drop_reasons": dict(reason_counter),
    }
    write_json(
        os.path.join(args.output_dir, f"{args.output_prefix}_step2_summary.json"),
        summary,
    )

    print(f"\nDone. Selected: {len(kept_manifest)}, Dropped: {len(dropped_manifest)}")


if __name__ == "__main__":
    main()
