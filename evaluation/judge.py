#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AuthTrace Evaluation Script

Computes three LLM-judged metrics for system predictions:
  - Answer Correctness (AC): holistic 0-3 rubric, normalized to [0, 100]
  - Evidence Recall (ER): fraction of gold evidence covered by predicted pack (x100)
  - Evidence Precision (EP): fraction of predicted evidence matching gold (x100)

Usage:
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_BASE_URL="https://api.openai.com/v1"  # or any compatible endpoint

    python judge.py \\
        --gold ../data/authtrace.jsonl \\
        --predictions predictions.jsonl \\
        --output results/ \\
        --model gpt-4o \\
        --workers 4

Prediction file format (JSONL):
    {
        "id": "luxun_q_000001",         # must match gold instance id
        "answer": "predicted answer...",
        "context_pack": [               # optional; required for ER/EP
            {"doc_id": "...", "text": "retrieved passage..."},
            ...
        ]
    }
"""

import os
import re
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI


# =========================================================
# Configuration
# =========================================================

MAX_PRED_EVIDENCE_UNITS = 200
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2.0

# Segment parameters for evidence canonicalization
SEG_TARGET_TOKENS = 120
SEG_MAX_TOKENS = 180
SEG_MIN_TOKENS = 40


# =========================================================
# Text normalization
# =========================================================

TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z0-9_]+|[^\s]")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")
CRLF_RE = re.compile(r"\r\n?")
SPACE_TAB_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize whitespace and line breaks."""
    text = (text or "").replace("　", " ")
    text = CRLF_RE.sub("\n", text)
    text = SPACE_TAB_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def normalize_quotes(text: str) -> str:
    """Normalize Unicode quotes to ASCII."""
    return (
        text.replace("“", '"').replace("”", '"')
        .replace("‘", "'").replace("’", "'")
    )


def canonicalize_evidence_text(text: str) -> str:
    """Canonicalize text for evidence matching."""
    return normalize_quotes(normalize_text(text))


def approx_token_count(text: str) -> int:
    """Approximate token count (Chinese char = 1, English word = 1)."""
    return len(TOKEN_RE.findall(text or ""))


def text_only_unit(unit: Dict[str, Any]) -> Dict[str, str]:
    """Strip metadata, keep only text for LLM judge."""
    return {"text": canonicalize_evidence_text(unit.get("text", ""))}


def text_only_units(units: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Deduplicate and strip metadata from evidence units."""
    out, seen = [], set()
    for u in units or []:
        compact = text_only_unit(u)
        text = compact["text"]
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(compact)
    return out


def compact_gold_claim_units(claims: List[Any]) -> List[str]:
    """Normalize and deduplicate gold claim units."""
    out, seen = [], set()
    for c in claims or []:
        text = normalize_text(str(c))
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


# =========================================================
# Evidence canonicalization (sentence-boundary segmentation)
# =========================================================

def split_into_sentences(text: str) -> List[str]:
    """Split text into sentences at Chinese/English punctuation."""
    text = normalize_text(text)
    if not text:
        return []
    sents = []
    for para in (p.strip() for p in text.split("\n") if p.strip()):
        for part in SENT_SPLIT_RE.split(para):
            part = part.strip()
            if part:
                sents.append(part)
    return sents


def hard_split(text: str, max_tokens: int = SEG_MAX_TOKENS) -> List[str]:
    """Force-split text that has no punctuation boundaries."""
    toks = TOKEN_RE.findall(text or "")
    if len(toks) <= max_tokens:
        return [text]
    return ["".join(toks[i:i + max_tokens]).strip()
            for i in range(0, len(toks), max_tokens)
            if "".join(toks[i:i + max_tokens]).strip()]


def canonical_segment_text(text: str) -> List[str]:
    """Segment text into ~SEG_TARGET_TOKENS chunks at sentence boundaries."""
    sentences = split_into_sentences(text)
    if not sentences:
        return []

    # Expand oversized sentences
    expanded = []
    for s in sentences:
        if approx_token_count(s) > SEG_MAX_TOKENS:
            expanded.extend(hard_split(s))
        else:
            expanded.append(s)

    chunks, cur, cur_len = [], [], 0
    for sent in expanded:
        sent_len = approx_token_count(sent)
        if not cur:
            cur, cur_len = [sent], sent_len
            continue
        if cur_len + sent_len > SEG_MAX_TOKENS:
            chunks.append("".join(cur).strip())
            cur, cur_len = [sent], sent_len
            continue
        cur.append(sent)
        cur_len += sent_len
        if cur_len >= SEG_TARGET_TOKENS:
            chunks.append("".join(cur).strip())
            cur, cur_len = [], 0

    if cur:
        tail = "".join(cur).strip()
        if chunks and approx_token_count(tail) < SEG_MIN_TOKENS:
            merged = chunks[-1] + tail
            if approx_token_count(merged) <= SEG_MAX_TOKENS:
                chunks[-1] = merged
            else:
                chunks.append(tail)
        else:
            chunks.append(tail)

    return [c for c in chunks if c.strip()]


def canonicalize_context_pack(raw_pack: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Canonicalize a system's context pack into standardized evidence units."""
    units = []
    for item in raw_pack:
        text = normalize_text(item.get("text", ""))
        if not text:
            continue
        for seg in canonical_segment_text(text):
            units.append({"text": seg})
    return text_only_units(units)


# =========================================================
# JSON parsing (robust to LLM output quirks)
# =========================================================

def extract_json_block(text: str) -> str:
    """Extract JSON from possibly fenced or wrapped text."""
    text = text.strip()
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        return fenced[0].strip()
    start_obj = text.find("{")
    start_arr = text.find("[")
    candidates = [i for i in [start_obj, start_arr] if i != -1]
    if not candidates:
        raise ValueError("No JSON found")
    start = min(candidates)
    for end in range(len(text), start, -1):
        try:
            json.loads(text[start:end].strip())
            return text[start:end].strip()
        except Exception:
            continue
    return text[start:].strip()


def repair_unescaped_quotes(text: str) -> str:
    """Attempt to fix unescaped quotes inside JSON strings."""
    chars = list(text)
    out, in_string, escape = [], False, False
    i, n = 0, len(chars)
    while i < n:
        ch = chars[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
        elif escape:
            out.append(ch)
            escape = False
        elif ch == '\\':
            out.append(ch)
            escape = True
        elif ch == '"':
            j = i + 1
            while j < n and chars[j] in " \t\r\n":
                j += 1
            if j >= n or chars[j] in [',', '}', ']', ':']:
                in_string = False
                out.append(ch)
            else:
                out.append('\\"')
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON with multiple fallback strategies."""
    try:
        raw = extract_json_block(text)
    except Exception:
        return None
    for attempt_text in [raw, normalize_quotes(raw), repair_unescaped_quotes(normalize_quotes(raw))]:
        try:
            return json.loads(attempt_text)
        except Exception:
            continue
    return None


# =========================================================
# Deterministic fast-path matching (avoids LLM calls)
# =========================================================

def build_pred_recall_index(pred_units: List[Dict[str, Any]]):
    """Build index for recall fast-path: exact match or substring."""
    pairs, exact_set = [], set()
    for ev in pred_units:
        doc_id = str(ev.get("doc_id", "")).strip()
        text = canonicalize_evidence_text(ev.get("text", ""))
        if not text:
            continue
        pairs.append((doc_id, text))
        exact_set.add(("", text))
        if doc_id:
            exact_set.add((doc_id, text))
    return pairs, exact_set


def recall_fast_covered(gold_ev: Dict[str, Any], pred_pairs, pred_exact_set) -> bool:
    """Check if gold evidence is trivially covered (exact/substring match)."""
    gold_doc = str(gold_ev.get("doc_id", "")).strip()
    gold_text = canonicalize_evidence_text(gold_ev.get("text", ""))
    if not gold_text:
        return False
    if (gold_doc, gold_text) in pred_exact_set or ("", gold_text) in pred_exact_set:
        return True
    for pred_doc, pred_text in pred_pairs:
        if not pred_text:
            continue
        if gold_doc and pred_doc and gold_doc != pred_doc:
            continue
        if gold_text in pred_text or pred_text in gold_text:
            return True
    return False


def build_gold_exact_index(gold_units: List[Dict[str, Any]]):
    """Build index for precision fast-path."""
    index = {}
    for i, ev in enumerate(gold_units):
        doc_id = str(ev.get("doc_id", "")).strip()
        text = canonicalize_evidence_text(ev.get("text", ""))
        if not text:
            continue
        index.setdefault(("", text), []).append(i)
        if doc_id:
            index.setdefault((doc_id, text), []).append(i)
    return index


def precision_fast_match(pred_ev: Dict[str, Any], gold_index) -> List[int]:
    """Check if predicted evidence trivially matches gold (exact/substring)."""
    pred_doc = str(pred_ev.get("doc_id", "")).strip()
    pred_text = canonicalize_evidence_text(pred_ev.get("text", ""))
    if not pred_text:
        return []
    matched = []
    if pred_doc:
        matched.extend(gold_index.get((pred_doc, pred_text), []))
    matched.extend(gold_index.get(("", pred_text), []))
    return list(dict.fromkeys(matched))


# =========================================================
# LLM Judge prompts (Chinese — matching paper evaluation)
# =========================================================

AC_SYSTEM_PROMPT = """你是一名严格的 benchmark answer judge。

你需要完成两个任务：
1. 逐条分析 gold_claim_units 的覆盖情况（用于诊断）。
2. 基于评分标准给出 0-3 的整体评分（最终指标）。

评分时必须同时考虑两个维度：
- 维度 A：gold claims 的覆盖程度
- 维度 B：答案中是否包含无关、错误或冗余内容

只输出 JSON，不要输出其他内容。"""

AC_USER_TEMPLATE = """请评测 Predicted Answer 的质量。

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第一步：逐条分析 claim 覆盖情况
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

对每条 gold_claim_unit，判断是否被 Predicted Answer 覆盖：
- supported：该 claim 被明确、正确覆盖
- partial：该 claim 只被部分覆盖，或表达过于模糊
- missing：该 claim 未被覆盖
- contradicted：Predicted Answer 与该 claim 明显矛盾

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第二步：检查无关内容
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

检查 Predicted Answer 是否存在以下问题：
- 引入了问题未询问的话题或事实
- 混入了其他文章或其他人物的信息
- 包含与 gold claims 矛盾的额外错误陈述
- 答案冗长重复，大量内容与核心问题无关

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第三步：基于评分标准给出 0-3 整体评分
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

■ 3 分 (Excellent)：
  • 所有或几乎所有核心 claims 被正确覆盖（supported）
  • 答案聚焦准确，无明显无关或错误内容

■ 2 分 (Good)：
  • 大部分核心 claims 被覆盖，有少量遗漏或细节不足
  • 或：claims 覆盖较完整，但包含一定量的无关内容（不影响核心判断）

■ 1 分 (Partial)：
  • 只覆盖了约一半或更少的 claims，有明显遗漏
  • 或：有较多无关/错误内容，干扰了核心答案的准确性
  • 或：虽然提到了部分相关信息，但关键论点缺失或偏离

■ 0 分 (Incorrect)：
  • 核心 claims 基本未被覆盖
  • 或：存在关键性事实错误或与 claims 的直接矛盾
  • 或：答案被大量无关内容淹没，无法提取有效信息
  • 或：答案与问题完全不相关

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
注意事项
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• 主判断依据是 gold_claim_units
• reference_answer 仅辅助理解答案范围，不要绕开 claims 直接凭印象打分
• 无关内容惩罚：少量额外背景（一两句铺垫）不应扣分；但若无关内容篇幅接近或超过有效内容，或包含错误事实，应降档

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【Query】
{query}

【Gold Claim Units】
{gold_claim_units_json}

【Reference Answer】
{reference_answer}

【Predicted Answer】
{predicted_answer}

请输出：
{{
  "claim_judgments": [
    {{"claim": "...", "status": "supported | partial | missing | contradicted", "reason": "一句话说明"}}
  ],
  "irrelevant_content": {{
    "has_irrelevant": true/false,
    "description": "简述无关内容情况，若无则写'无'"
  }},
  "score": 0-3 的整数,
  "reason": "综合 claim 覆盖和无关内容，一句话说明给分理由"
}}"""

EVIDENCE_JUDGE_SYSTEM = """你是一名严格的 benchmark evidence judge。

要求：
1. Evidence Recall：判断 gold evidence 是否被预测 context 覆盖。
2. Evidence Precision：判断预测 evidence 是否命中 gold evidence。
3. 不要将 answer correctness 与 evidence quality 混为一谈。
4. 只输出 JSON。"""

ER_USER_TEMPLATE = """请判断：给定的 gold evidence unit 是否被预测 context 覆盖。

覆盖标准：
1. 不要求字面完全一致
2. 允许更长摘录、更短摘录、基本等价的原文片段
3. 只要预测 context 中包含足以承载该 gold evidence 关键信息的片段，即判为 covered=1
4. 否则 covered=0

【Query】
{query}

【Gold Evidence Unit】
{gold_evidence_unit_json}

【Predicted Context Pack】
{predicted_context_pack_json}

请只输出 JSON：
{{"covered": 0 或 1, "reason": "一句话说明"}}"""

EP_USER_TEMPLATE = """请判断：该预测 evidence unit 是否命中 gold evidence。

判定标准：
1. matched=1：该预测 evidence unit 能与 gold_evidence_units 中至少一条证据对齐、覆盖或基本等价
2. matched=0：该预测 evidence unit 无法与任何 gold evidence 对齐
3. 不要因为 predicted evidence unit 包含 gold evidence 之外的额外上下文就直接判为 0；若其中包含支撑 query / gold evidence 关键信息的内容，且额外内容不明显误导，应判为 matched=1

【Query】
{query}

【Gold Evidence Units】
{gold_evidence_units_json}

【Predicted Evidence Unit】
{predicted_evidence_unit_json}

请只输出 JSON：
{{"matched": 0 或 1, "matched_gold_indices": [命中的 gold evidence 下标(从0开始)，若无则为空数组], "reason": "一句话说明"}}"""


# =========================================================
# LLM client
# =========================================================

class LLMJudge:
    """OpenAI-compatible API wrapper with retry logic."""

    def __init__(self, model: str, temperature: float = 0.0):
        api_key = os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL", os.environ.get("OPENAI_API_BASE"))
        if not api_key:
            raise ValueError(
                "OPENAI_API_KEY not set. Please export it before running.\n"
                "Supports OpenAI, Azure, vLLM, or any /v1/chat/completions endpoint."
            )
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model = model
        self.temperature = temperature

    def call(self, system: str, user: str, max_tokens: int = 2048) -> str:
        """Call the LLM with retry logic."""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                )
                content = resp.choices[0].message.content.strip()
                if not content:
                    raise ValueError("Empty response")
                return content
            except Exception as e:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_SLEEP_SECONDS * attempt)
                else:
                    raise RuntimeError(f"LLM call failed after {MAX_RETRIES} retries: {e}")


# =========================================================
# AC judge
# =========================================================

VALID_SCORES = {0, 1, 2, 3}
CLAIM_STATUSES = {"supported", "partial", "missing", "contradicted"}


def judge_answer_correctness(
    llm: LLMJudge, query: str, gold_claims: List[str],
    reference_answer: str, pred_answer: str,
) -> Tuple[float, int, Dict[str, Any]]:
    """Returns (ac_0_100, raw_score_0_3, detail)."""
    prompt = AC_USER_TEMPLATE.format(
        query=query,
        gold_claim_units_json=json.dumps(gold_claims, ensure_ascii=False, indent=2),
        reference_answer=reference_answer,
        predicted_answer=pred_answer,
    )
    raw = llm.call(AC_SYSTEM_PROMPT, prompt, max_tokens=3000)
    parsed = safe_json_loads(raw)
    if not parsed:
        raise ValueError(f"AC parse failed: {raw[:200]}")

    cjs = parsed.get("claim_judgments", [])
    if not isinstance(cjs, list) or len(cjs) != len(gold_claims):
        raise ValueError(f"claim_judgments count mismatch")
    for i, cj in enumerate(cjs):
        if str(cj.get("status", "")).strip() not in CLAIM_STATUSES:
            raise ValueError(f"Invalid status in claim {i}")

    score = int(parsed.get("score", -1))
    if score not in VALID_SCORES:
        raise ValueError(f"Invalid score: {score}")

    ac = score / 3.0 * 100.0
    detail = {
        "score": score, "ac": round(ac, 2),
        "claim_judgments": cjs,
        "irrelevant_content": parsed.get("irrelevant_content", {}),
        "reason": parsed.get("reason", ""),
    }
    return ac, score, detail


# =========================================================
# ER judge
# =========================================================

def judge_one_recall(llm: LLMJudge, query: str, gold_ev: Dict, pred_units: List) -> Tuple[int, str]:
    """Judge coverage of a single gold evidence unit."""
    prompt = ER_USER_TEMPLATE.format(
        query=query,
        gold_evidence_unit_json=json.dumps(text_only_unit(gold_ev), ensure_ascii=False, indent=2),
        predicted_context_pack_json=json.dumps(text_only_units(pred_units), ensure_ascii=False, indent=2),
    )
    raw = llm.call(EVIDENCE_JUDGE_SYSTEM, prompt, max_tokens=512)
    parsed = safe_json_loads(raw)
    if not parsed or parsed.get("covered") not in (0, 1):
        raise ValueError(f"ER parse failed: {raw[:200]}")
    return int(parsed["covered"]), parsed.get("reason", "")


def judge_evidence_recall(
    llm: LLMJudge, query: str,
    gold_units: List[Dict], pred_units: List[Dict],
    workers: int = 4,
) -> Tuple[float, List[Dict]]:
    """Compute ER = covered / total * 100."""
    if not gold_units:
        return 0.0, []

    pred_units = pred_units[:MAX_PRED_EVIDENCE_UNITS]
    pairs, exact_set = build_pred_recall_index(pred_units)
    details = [None] * len(gold_units)
    covered = 0
    pending = []

    for i, ev in enumerate(gold_units):
        if recall_fast_covered(ev, pairs, exact_set):
            covered += 1
            details[i] = {"idx": i, "covered": 1, "reason": "fast_match"}
        else:
            pending.append(i)

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(judge_one_recall, llm, query, gold_units[i], pred_units): i for i in pending}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    c, reason = fut.result()
                    covered += c
                    details[i] = {"idx": i, "covered": c, "reason": reason}
                except Exception as e:
                    details[i] = {"idx": i, "covered": 0, "reason": f"error: {e}"}

    return covered / len(gold_units) * 100.0, [d for d in details if d]


# =========================================================
# EP judge
# =========================================================

def judge_one_precision(llm: LLMJudge, query: str, pred_ev: Dict, gold_units: List) -> Tuple[int, List[int], str]:
    """Judge whether a single predicted unit matches gold."""
    prompt = EP_USER_TEMPLATE.format(
        query=query,
        gold_evidence_units_json=json.dumps(text_only_units(gold_units), ensure_ascii=False, indent=2),
        predicted_evidence_unit_json=json.dumps(text_only_unit(pred_ev), ensure_ascii=False, indent=2),
    )
    raw = llm.call(EVIDENCE_JUDGE_SYSTEM, prompt, max_tokens=512)
    parsed = safe_json_loads(raw)
    if not parsed or parsed.get("matched") not in (0, 1):
        raise ValueError(f"EP parse failed: {raw[:200]}")
    matched = int(parsed["matched"])
    indices = [int(x) for x in (parsed.get("matched_gold_indices") or []) if isinstance(x, (int, float))]
    return matched, indices, parsed.get("reason", "")


def judge_evidence_precision(
    llm: LLMJudge, query: str,
    gold_units: List[Dict], pred_units: List[Dict],
    workers: int = 4,
) -> Tuple[float, List[Dict]]:
    """Compute EP = matched / total * 100."""
    if not pred_units:
        return 0.0, []

    pred_units = pred_units[:MAX_PRED_EVIDENCE_UNITS]
    gold_index = build_gold_exact_index(gold_units)
    details = [None] * len(pred_units)
    matched = 0
    pending = []

    for j, ev in enumerate(pred_units):
        indices = precision_fast_match(ev, gold_index)
        if indices:
            matched += 1
            details[j] = {"idx": j, "matched": 1, "gold_indices": indices, "reason": "fast_match"}
        else:
            pending.append(j)

    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(judge_one_precision, llm, query, pred_units[j], gold_units): j for j in pending}
            for fut in as_completed(futs):
                j = futs[fut]
                try:
                    m, indices, reason = fut.result()
                    matched += m
                    details[j] = {"idx": j, "matched": m, "gold_indices": indices, "reason": reason}
                except Exception as e:
                    details[j] = {"idx": j, "matched": 0, "gold_indices": [], "reason": f"error: {e}"}

    return matched / len(pred_units) * 100.0, [d for d in details if d]


# =========================================================
# I/O and summary
# =========================================================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_gold_index(path: str) -> Dict[str, Dict[str, Any]]:
    return {row["id"]: row for row in load_jsonl(path)}


def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate metrics overall and by fan-in setting."""
    def agg(rows):
        if not rows:
            return {"n": 0, "AC": None, "ER": None, "EP": None}
        acs = [r["metrics"]["AC"] for r in rows if r["metrics"]["AC"] is not None]
        ers = [r["metrics"]["ER"] for r in rows if r["metrics"]["ER"] is not None]
        eps = [r["metrics"]["EP"] for r in rows if r["metrics"]["EP"] is not None]
        return {
            "n": len(rows),
            "AC": round(sum(acs) / len(acs), 2) if acs else None,
            "ER": round(sum(ers) / len(ers), 2) if ers else None,
            "EP": round(sum(eps) / len(eps), 2) if eps else None,
        }

    # Fan-in settings per paper: Single=1, Low=2, High>=3
    single = [r for r in results if r["fan_in"] == 1]
    low = [r for r in results if r["fan_in"] == 2]
    high = [r for r in results if r["fan_in"] >= 3]

    return {
        "overall": agg(results),
        "by_setting": {
            "single_doc (fan-in=1)": agg(single),
            "low_multi_doc (fan-in=2)": agg(low),
            "high_multi_doc (fan-in>=3)": agg(high),
        },
        "by_author": {
            a: agg([r for r in results if r["author_id"] == a])
            for a in sorted(set(r["author_id"] for r in results))
        },
    }


# =========================================================
# Main pipeline
# =========================================================

def evaluate(args):
    print(f"Loading gold: {args.gold}")
    gold_index = load_gold_index(args.gold)
    print(f"  {len(gold_index)} instances")

    print(f"Loading predictions: {args.predictions}")
    predictions = load_jsonl(args.predictions)
    print(f"  {len(predictions)} predictions")

    llm = LLMJudge(model=args.model)
    os.makedirs(args.output, exist_ok=True)

    results, skipped = [], 0

    for idx, pred in enumerate(predictions, 1):
        pred_id = pred.get("id", "")
        gold = gold_index.get(pred_id)
        if gold is None:
            print(f"  [SKIP] id='{pred_id}' not in gold")
            skipped += 1
            continue

        query = gold["query"]
        claims = compact_gold_claim_units(gold["gold_claim_units"])
        ref_answer = normalize_text(gold["reference_answer"])
        gold_ev = gold["gold_evidence_units"]
        pred_answer = pred.get("answer", "")
        raw_context = pred.get("context_pack", []) or []
        pred_context = canonicalize_context_pack(raw_context) if raw_context else []

        print(f"  [{idx}/{len(predictions)}] {pred_id}", end="", flush=True)

        # AC
        try:
            ac, score, ac_detail = judge_answer_correctness(llm, query, claims, ref_answer, pred_answer)
        except Exception as e:
            print(f" AC_ERR:{e}")
            ac, score, ac_detail = 0.0, 0, {"error": str(e)}

        # ER + EP
        er, ep = None, None
        if pred_context and gold_ev:
            try:
                er, _ = judge_evidence_recall(llm, query, gold_ev, pred_context, workers=args.workers)
            except Exception as e:
                er = 0.0
            try:
                ep, _ = judge_evidence_precision(llm, query, gold_ev, pred_context, workers=args.workers)
            except Exception as e:
                ep = 0.0

        result = {
            "id": pred_id,
            "author_id": gold["author_id"],
            "fan_in": gold["fan_in"],
            "task_type": gold["task_type"],
            "metrics": {"AC": round(ac, 2), "ER": round(er, 2) if er is not None else None, "EP": round(ep, 2) if ep is not None else None},
        }
        results.append(result)

        er_s = f" ER={er:.1f}" if er is not None else ""
        ep_s = f" EP={ep:.1f}" if ep is not None else ""
        print(f" → AC={ac:.1f}({score}/3){er_s}{ep_s}")

    # Write outputs
    out_path = os.path.join(args.output, "instance_scores.jsonl")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = compute_summary(results)
    with open(os.path.join(args.output, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"Done. Scored: {len(results)} | Skipped: {skipped}")
    print(f"Results: {out_path}")
    o = summary["overall"]
    print(f"Overall — AC: {o['AC']}  ER: {o['ER']}  EP: {o['EP']}")


def main():
    parser = argparse.ArgumentParser(description="AuthTrace evaluation (AC / ER / EP)")
    parser.add_argument("--gold", required=True, help="Gold file (authtrace.jsonl)")
    parser.add_argument("--predictions", required=True, help="Predictions file (JSONL)")
    parser.add_argument("--output", default="./eval_results", help="Output directory")
    parser.add_argument("--model", default="gpt-4o", help="Judge model (default: gpt-4o)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for ER/EP")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
