#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AuthTrace Evaluation Script

评测系统预测结果，计算三项指标：
  - Answer Correctness (AC): 基于 holistic 0-3 rubric，归一化到 [0, 100]
  - Evidence Recall (ER): gold evidence 被预测 context 覆盖的比例 × 100
  - Evidence Precision (EP): 预测 evidence 命中 gold evidence 的比例 × 100

使用方法:
    export OPENAI_API_KEY="your-api-key"
    export OPENAI_BASE_URL="https://api.openai.com/v1"  # 或任何兼容端点

    python judge.py \
        --gold ../data/authtrace.jsonl \
        --predictions predictions.jsonl \
        --output results/ \
        --model gpt-4o \
        --workers 4

预测文件格式 (JSONL, 每行一个 JSON):
    {
        "id": "luxun_q_000001",         # 必须与 gold instance id 匹配
        "answer": "系统生成的回答...",
        "context_pack": [               # 可选；计算 ER/EP 时必须提供
            {"doc_id": "doc_name", "text": "检索到的段落..."},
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
# 配置
# =========================================================

MAX_PRED_EVIDENCE_UNITS = 200   # 最多评测多少条预测 evidence units
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 2.0

# Evidence 切分参数
SEG_TARGET_TOKENS = 120
SEG_MAX_TOKENS = 180
SEG_MIN_TOKENS = 40


# =========================================================
# 文本工具
# =========================================================

TOKEN_RE = re.compile(r"[一-鿿]|[A-Za-z0-9_]+|[^\s]")
SENT_SPLIT_RE = re.compile(r'(?<=[。！？!?；;])')
CRLF_RE = re.compile(r"\r\n?")
SPACE_TAB_RE = re.compile(r"[ \t]+")
MULTI_NL_RE = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("　", " ")
    text = CRLF_RE.sub("\n", text)
    text = SPACE_TAB_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def normalize_quotes(text: str) -> str:
    return (
        text.replace("“", '"').replace("”", '"')
        .replace("‘", "'").replace("’", "'")
    )


def canonicalize_evidence_text(text: str) -> str:
    return normalize_quotes(normalize_text(text))


def approx_token_count(text: str) -> int:
    return len(TOKEN_RE.findall(text or ""))


def text_only_unit(unit: Dict[str, Any]) -> Dict[str, str]:
    """仅保留 text 字段，供 LLM judge 使用（避免元信息干扰判断）。"""
    return {"text": canonicalize_evidence_text(unit.get("text", ""))}


def text_only_units(units: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """去重并剥离元信息。"""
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
    out, seen = [], set()
    for c in claims or []:
        text = normalize_text(str(c))
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


# =========================================================
# Evidence 规范化切分
# =========================================================

def split_into_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    sents = []
    for para in paragraphs:
        parts = SENT_SPLIT_RE.split(para)
        for p in parts:
            p = p.strip()
            if p:
                sents.append(p)
    return sents


def hard_split_long_text(text: str, max_tokens: int = SEG_MAX_TOKENS) -> List[str]:
    toks = TOKEN_RE.findall(text or "")
    if len(toks) <= max_tokens:
        return [text]
    chunks = []
    for i in range(0, len(toks), max_tokens):
        chunk = "".join(toks[i:i + max_tokens]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def canonical_segment_text(
    text: str,
    target_tokens: int = SEG_TARGET_TOKENS,
    max_tokens: int = SEG_MAX_TOKENS,
    min_tokens: int = SEG_MIN_TOKENS,
) -> List[str]:
    """将长文本按句子边界切分为 ~target_tokens 的片段。"""
    sentences = split_into_sentences(text)
    if not sentences:
        return []
    expanded = []
    for s in sentences:
        if approx_token_count(s) > max_tokens:
            expanded.extend(hard_split_long_text(s, max_tokens=max_tokens))
        else:
            expanded.append(s)

    chunks, cur, cur_len = [], [], 0
    for sent in expanded:
        sent_len = approx_token_count(sent)
        if not cur:
            cur, cur_len = [sent], sent_len
            continue
        if cur_len + sent_len > max_tokens:
            chunks.append("".join(cur).strip())
            cur, cur_len = [sent], sent_len
            continue
        cur.append(sent)
        cur_len += sent_len
        if cur_len >= target_tokens:
            chunks.append("".join(cur).strip())
            cur, cur_len = [], 0

    if cur:
        tail = "".join(cur).strip()
        if chunks and approx_token_count(tail) < min_tokens:
            merged = chunks[-1] + tail
            if approx_token_count(merged) <= max_tokens:
                chunks[-1] = merged
            else:
                chunks.append(tail)
        else:
            chunks.append(tail)
    return [c for c in chunks if c.strip()]


def canonicalize_context_pack(raw_context_pack: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """将系统输出的 context pack 统一切分为规范化 evidence units。"""
    canonical_units = []
    for item in raw_context_pack:
        text = normalize_text(item.get("text", ""))
        if not text:
            continue
        segments = canonical_segment_text(text)
        for seg in segments:
            canonical_units.append({"text": seg})
    return text_only_units(canonical_units)


# =========================================================
# JSON 解析工具
# =========================================================

def extract_json_block(text: str) -> str:
    text = text.strip()
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        return fenced[0].strip()
    start_obj = text.find("{")
    start_arr = text.find("[")
    candidates = [i for i in [start_obj, start_arr] if i != -1]
    if not candidates:
        raise ValueError("未找到 JSON 起始符号")
    start = min(candidates)
    for end in range(len(text), start, -1):
        chunk = text[start:end].strip()
        try:
            json.loads(chunk)
            return chunk
        except Exception:
            continue
    return text[start:].strip()


def repair_unescaped_quotes(text: str) -> str:
    chars = list(text)
    out = []
    in_string, escape = False, False
    i, n = 0, len(chars)
    while i < n:
        ch = chars[i]
        if not in_string:
            if ch == '"':
                in_string = True
            out.append(ch)
            i += 1
            continue
        if escape:
            out.append(ch)
            escape = False
            i += 1
            continue
        if ch == '\\':
            out.append(ch)
            escape = True
            i += 1
            continue
        if ch == '"':
            j = i + 1
            while j < n and chars[j] in " \t\r\n":
                j += 1
            if j >= n or chars[j] in [',', '}', ']', ':']:
                in_string = False
                out.append(ch)
            else:
                out.append('\\"')
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    try:
        raw = extract_json_block(text)
    except Exception:
        return None
    try:
        return json.loads(raw)
    except Exception:
        pass
    raw2 = normalize_quotes(raw)
    try:
        return json.loads(raw2)
    except Exception:
        pass
    raw3 = repair_unescaped_quotes(raw2)
    try:
        return json.loads(raw3)
    except Exception:
        return None


# =========================================================
# 确定性快速匹配（避免不必要的 LLM 调用）
# =========================================================

def build_pred_recall_index(pred_context_units: List[Dict[str, Any]]):
    """构建 pred context 的索引，用于 recall 快速判定。"""
    pred_pairs = []
    pred_exact_set = set()
    for ev in pred_context_units:
        doc_id = str(ev.get("doc_id", "")).strip()
        text = canonicalize_evidence_text(ev.get("text", ""))
        if not text:
            continue
        pred_pairs.append((doc_id, text))
        pred_exact_set.add(("", text))
        if doc_id:
            pred_exact_set.add((doc_id, text))
    return pred_pairs, pred_exact_set


def recall_fast_covered(gold_ev: Dict[str, Any], pred_pairs, pred_exact_set) -> bool:
    """
    Recall 确定性快速路径：精确匹配 / 子串包含。
    满足时直接判定 covered=1，无需调用 LLM。
    """
    gold_doc_id = str(gold_ev.get("doc_id", "")).strip()
    gold_text = canonicalize_evidence_text(gold_ev.get("text", ""))
    if not gold_text:
        return False
    if (gold_doc_id, gold_text) in pred_exact_set or ("", gold_text) in pred_exact_set:
        return True
    for pred_doc_id, pred_text in pred_pairs:
        if not pred_text:
            continue
        if gold_doc_id and pred_doc_id and gold_doc_id != pred_doc_id:
            continue
        if gold_text in pred_text or pred_text in gold_text:
            return True
    return False


def build_gold_exact_index(gold_evidence_units: List[Dict[str, Any]]):
    """构建 gold evidence 的索引，用于 precision 快速判定。"""
    index = {}
    for i, gold_ev in enumerate(gold_evidence_units):
        gold_doc_id = str(gold_ev.get("doc_id", "")).strip()
        gold_text = canonicalize_evidence_text(gold_ev.get("text", ""))
        if not gold_text:
            continue
        index.setdefault(("", gold_text), []).append(i)
        if gold_doc_id:
            index.setdefault((gold_doc_id, gold_text), []).append(i)
    return index


def precision_fast_match(pred_ev: Dict[str, Any], gold_exact_index) -> List[int]:
    """Precision 确定性快速路径：精确匹配 / 子串包含。"""
    pred_doc_id = str(pred_ev.get("doc_id", "")).strip()
    pred_text = canonicalize_evidence_text(pred_ev.get("text", ""))
    if not pred_text:
        return []
    matched = []
    if pred_doc_id:
        matched.extend(gold_exact_index.get((pred_doc_id, pred_text), []))
    matched.extend(gold_exact_index.get(("", pred_text), []))
    return list(dict.fromkeys(matched))


# =========================================================
# LLM Judge Prompts
# =========================================================

# ── Answer Correctness (AC) ──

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


# ── Evidence Recall (ER) ──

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


# ── Evidence Precision (EP) ──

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
# LLM 调用
# =========================================================

class LLMJudge:
    """OpenAI-compatible API 调用封装（支持任何 /v1/chat/completions 端点）。"""

    def __init__(self, model: str, temperature: float = 0.0):
        api_key = os.environ.get("OPENAI_API_KEY")
        api_base = os.environ.get("OPENAI_BASE_URL", os.environ.get("OPENAI_API_BASE"))

        if not api_key:
            raise ValueError(
                "请设置环境变量 OPENAI_API_KEY。\n"
                "支持 OpenAI、Azure OpenAI、vLLM 等任何兼容 /v1/chat/completions 的端点。"
            )

        kwargs = {"api_key": api_key}
        if api_base:
            kwargs["base_url"] = api_base

        self.client = OpenAI(**kwargs)
        self.model = model
        self.temperature = temperature

    def call(self, system: str, user: str, max_tokens: int = 2048) -> str:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=max_tokens,
                    temperature=self.temperature,
                )
                content = response.choices[0].message.content.strip()
                if not content:
                    raise ValueError("模型返回空内容")
                return content
            except Exception as e:
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_SLEEP_SECONDS * attempt)
                else:
                    raise RuntimeError(f"LLM 调用失败 ({MAX_RETRIES} 次重试后): {e}")


# =========================================================
# Answer Correctness (AC) 评测
# =========================================================

VALID_SCORES = {0, 1, 2, 3}
CLAIM_STATUS_SET = {"supported", "partial", "missing", "contradicted"}


def judge_answer_correctness(
    llm: LLMJudge,
    query: str,
    gold_claim_units: List[str],
    reference_answer: str,
    pred_answer: str,
) -> Tuple[float, int, Dict[str, Any]]:
    """
    评测答案正确性。
    返回 (ac_score_0_100, raw_score_0_3, detail_dict)。
    AC = raw_score / 3 × 100
    """
    user_prompt = AC_USER_TEMPLATE.format(
        query=query,
        gold_claim_units_json=json.dumps(gold_claim_units, ensure_ascii=False, indent=2),
        reference_answer=reference_answer,
        predicted_answer=pred_answer,
    )

    raw = llm.call(AC_SYSTEM_PROMPT, user_prompt, max_tokens=3000)
    parsed = safe_json_loads(raw)

    if not parsed:
        raise ValueError(f"AC judge JSON 解析失败: {raw[:200]}")

    # 解析 claim judgments
    claim_judgments = parsed.get("claim_judgments")
    if not isinstance(claim_judgments, list):
        raise ValueError(f"缺少 claim_judgments")
    if len(claim_judgments) != len(gold_claim_units):
        raise ValueError(
            f"claim_judgments 数量不一致: {len(claim_judgments)} vs {len(gold_claim_units)}"
        )

    normalized_cjs = []
    for i, row in enumerate(claim_judgments):
        if not isinstance(row, dict):
            raise ValueError(f"claim judgment 格式非法: {row}")
        status = str(row.get("status", "")).strip()
        if status not in CLAIM_STATUS_SET:
            raise ValueError(f"非法 claim status: {status}")
        normalized_cjs.append({
            "claim": gold_claim_units[i],
            "status": status,
            "reason": str(row.get("reason", "")).strip(),
        })

    # 解析 score
    score = parsed.get("score")
    try:
        score = int(score)
    except (TypeError, ValueError):
        raise ValueError(f"非法 score 值: {parsed.get('score')}")
    if score not in VALID_SCORES:
        raise ValueError(f"score 必须是 0-3，得到: {score}")

    # 解析 irrelevant content
    irr = parsed.get("irrelevant_content", {})
    if not isinstance(irr, dict):
        irr = {}

    ac = score / 3.0 * 100.0

    detail = {
        "score": score,
        "ac": round(ac, 2),
        "claim_judgments": normalized_cjs,
        "irrelevant_content": {
            "has_irrelevant": bool(irr.get("has_irrelevant", False)),
            "description": str(irr.get("description", "")).strip(),
        },
        "reason": str(parsed.get("reason", "")).strip(),
    }
    return ac, score, detail


# =========================================================
# Evidence Recall (ER) 评测
# =========================================================

def judge_one_recall_unit(
    llm: LLMJudge, query: str, gold_ev: Dict[str, Any],
    pred_context_units: List[Dict[str, Any]],
) -> Tuple[int, str]:
    """判断单条 gold evidence 是否被覆盖。"""
    user_prompt = ER_USER_TEMPLATE.format(
        query=query,
        gold_evidence_unit_json=json.dumps(text_only_unit(gold_ev), ensure_ascii=False, indent=2),
        predicted_context_pack_json=json.dumps(
            text_only_units(pred_context_units), ensure_ascii=False, indent=2
        ),
    )
    raw = llm.call(EVIDENCE_JUDGE_SYSTEM, user_prompt, max_tokens=512)
    parsed = safe_json_loads(raw)
    if not parsed or parsed.get("covered") not in (0, 1):
        raise ValueError(f"ER judge 解析失败: {raw[:200]}")
    return int(parsed["covered"]), parsed.get("reason", "")


def judge_evidence_recall(
    llm: LLMJudge, query: str,
    gold_evidence_units: List[Dict[str, Any]],
    pred_context_units: List[Dict[str, Any]],
    workers: int = 4,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    计算 Evidence Recall。
    ER = 被覆盖的 gold units 数 / gold units 总数 × 100
    """
    if not gold_evidence_units:
        return 0.0, []

    pred_context_units = pred_context_units[:MAX_PRED_EVIDENCE_UNITS]
    pred_pairs, pred_exact_set = build_pred_recall_index(pred_context_units)

    details: List[Optional[Dict[str, Any]]] = [None] * len(gold_evidence_units)
    covered_count = 0
    pending = []

    # 确定性快速路径
    for i, gold_ev in enumerate(gold_evidence_units):
        if recall_fast_covered(gold_ev, pred_pairs, pred_exact_set):
            covered_count += 1
            details[i] = {"gold_idx": i, "covered": 1, "reason": "exact_or_substring_match"}
        else:
            pending.append(i)

    # LLM judge（并发）
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {
                ex.submit(
                    judge_one_recall_unit, llm, query,
                    gold_evidence_units[i], pred_context_units
                ): i
                for i in pending
            }
            for fut in as_completed(future_map):
                i = future_map[fut]
                try:
                    covered, reason = fut.result()
                    covered_count += covered
                    details[i] = {"gold_idx": i, "covered": covered, "reason": reason}
                except Exception as e:
                    details[i] = {"gold_idx": i, "covered": 0, "reason": f"error: {e}"}

    er = covered_count / len(gold_evidence_units) * 100.0
    return er, [d for d in details if d is not None]


# =========================================================
# Evidence Precision (EP) 评测
# =========================================================

def judge_one_precision_unit(
    llm: LLMJudge, query: str,
    pred_ev: Dict[str, Any],
    gold_evidence_units: List[Dict[str, Any]],
) -> Tuple[int, List[int], str]:
    """判断单条预测 evidence 是否命中 gold。"""
    user_prompt = EP_USER_TEMPLATE.format(
        query=query,
        gold_evidence_units_json=json.dumps(
            text_only_units(gold_evidence_units), ensure_ascii=False, indent=2
        ),
        predicted_evidence_unit_json=json.dumps(
            text_only_unit(pred_ev), ensure_ascii=False, indent=2
        ),
    )
    raw = llm.call(EVIDENCE_JUDGE_SYSTEM, user_prompt, max_tokens=512)
    parsed = safe_json_loads(raw)
    if not parsed or parsed.get("matched") not in (0, 1):
        raise ValueError(f"EP judge 解析失败: {raw[:200]}")
    matched = int(parsed["matched"])
    indices = parsed.get("matched_gold_indices", [])
    if not isinstance(indices, list):
        indices = []
    clean_indices = [int(x) for x in indices if isinstance(x, (int, float))]
    return matched, clean_indices, parsed.get("reason", "")


def judge_evidence_precision(
    llm: LLMJudge, query: str,
    gold_evidence_units: List[Dict[str, Any]],
    pred_context_units: List[Dict[str, Any]],
    workers: int = 4,
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    计算 Evidence Precision。
    EP = 命中 gold 的预测 units 数 / 预测 units 总数 × 100
    """
    if not pred_context_units:
        return 0.0, []

    pred_context_units = pred_context_units[:MAX_PRED_EVIDENCE_UNITS]
    gold_exact_index = build_gold_exact_index(gold_evidence_units)

    details: List[Optional[Dict[str, Any]]] = [None] * len(pred_context_units)
    matched_count = 0
    pending = []

    # 确定性快速路径
    for j, pred_ev in enumerate(pred_context_units):
        matched_indices = precision_fast_match(pred_ev, gold_exact_index)
        if matched_indices:
            matched_count += 1
            details[j] = {
                "pred_idx": j, "matched": 1,
                "matched_gold_indices": matched_indices,
                "reason": "exact_or_substring_match",
            }
        else:
            pending.append(j)

    # LLM judge（并发）
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            future_map = {
                ex.submit(
                    judge_one_precision_unit, llm, query,
                    pred_context_units[j], gold_evidence_units
                ): j
                for j in pending
            }
            for fut in as_completed(future_map):
                j = future_map[fut]
                try:
                    matched, indices, reason = fut.result()
                    matched_count += matched
                    details[j] = {
                        "pred_idx": j, "matched": matched,
                        "matched_gold_indices": indices, "reason": reason,
                    }
                except Exception as e:
                    details[j] = {
                        "pred_idx": j, "matched": 0,
                        "matched_gold_indices": [], "reason": f"error: {e}",
                    }

    ep = matched_count / len(pred_context_units) * 100.0
    return ep, [d for d in details if d is not None]


# =========================================================
# I/O
# =========================================================

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_gold_index(path: str) -> Dict[str, Dict[str, Any]]:
    """加载 gold 数据并按 id 索引。"""
    rows = load_jsonl(path)
    return {row["id"]: row for row in rows}


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# =========================================================
# 汇总统计
# =========================================================

def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算整体及按 fan-in setting 分组的统计。"""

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

    single = [r for r in results if r["fan_in"] == 1]
    low_multi = [r for r in results if r["fan_in"] in (2, 3)]
    high_multi = [r for r in results if r["fan_in"] >= 4]

    return {
        "overall": agg(results),
        "by_setting": {
            "single_doc (fan-in=1)": agg(single),
            "low_multi_doc (fan-in=2-3)": agg(low_multi),
            "high_multi_doc (fan-in>=4)": agg(high_multi),
        },
        "by_author": {
            author: agg([r for r in results if r["author_id"] == author])
            for author in sorted(set(r["author_id"] for r in results))
        },
    }


# =========================================================
# 主流程
# =========================================================

def evaluate(args):
    print(f"加载 gold 数据: {args.gold}")
    gold_index = load_gold_index(args.gold)
    print(f"  {len(gold_index)} 条 gold 实例")

    print(f"加载预测结果: {args.predictions}")
    predictions = load_jsonl(args.predictions)
    print(f"  {len(predictions)} 条预测")

    llm = LLMJudge(model=args.model, temperature=0.0)
    os.makedirs(args.output, exist_ok=True)

    results = []
    skipped = 0

    for idx, pred in enumerate(predictions, 1):
        pred_id = pred.get("id", "")
        gold = gold_index.get(pred_id)

        if gold is None:
            print(f"  [WARN] id='{pred_id}' 在 gold 中未找到，跳过")
            skipped += 1
            continue

        query = gold["query"]
        gold_claim_units = compact_gold_claim_units(gold["gold_claim_units"])
        reference_answer = normalize_text(gold["reference_answer"])
        gold_evidence_units = gold["gold_evidence_units"]

        pred_answer = pred.get("answer", "")
        raw_pred_context = pred.get("context_pack", []) or []
        pred_context = canonicalize_context_pack(raw_pred_context) if raw_pred_context else []

        print(f"  [{idx}/{len(predictions)}] {pred_id}...", end="", flush=True)

        # 1) Answer Correctness
        try:
            ac, raw_score, ac_detail = judge_answer_correctness(
                llm, query, gold_claim_units, reference_answer, pred_answer
            )
        except Exception as e:
            print(f" AC错误: {e}")
            ac, raw_score, ac_detail = 0.0, 0, {"error": str(e)}

        # 2) Evidence Recall
        er, er_detail = None, []
        if pred_context and gold_evidence_units:
            try:
                er, er_detail = judge_evidence_recall(
                    llm, query, gold_evidence_units, pred_context,
                    workers=args.workers,
                )
            except Exception as e:
                print(f" ER错误: {e}")
                er = 0.0

        # 3) Evidence Precision
        ep, ep_detail = None, []
        if pred_context and gold_evidence_units:
            try:
                ep, ep_detail = judge_evidence_precision(
                    llm, query, gold_evidence_units, pred_context,
                    workers=args.workers,
                )
            except Exception as e:
                print(f" EP错误: {e}")
                ep = 0.0

        result = {
            "id": pred_id,
            "author_id": gold["author_id"],
            "fan_in": gold["fan_in"],
            "task_type": gold["task_type"],
            "metrics": {
                "AC": round(ac, 2),
                "AC_raw_score": raw_score,
                "ER": round(er, 2) if er is not None else None,
                "EP": round(ep, 2) if ep is not None else None,
            },
            "details": {
                "ac": ac_detail,
                "er": er_detail,
                "ep": ep_detail,
            },
        }
        results.append(result)

        er_str = f" ER={er:.1f}" if er is not None else ""
        ep_str = f" EP={ep:.1f}" if ep is not None else ""
        print(f" AC={ac:.1f}(score={raw_score}/3){er_str}{ep_str}")

    # 写出结果
    results_path = os.path.join(args.output, "instance_scores.jsonl")
    write_jsonl(results_path, results)

    summary = compute_summary(results)
    summary_path = os.path.join(args.output, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"评测完成")
    print(f"  已评测: {len(results)}  |  跳过: {skipped}")
    print(f"  详细结果: {results_path}")
    print(f"  汇总统计: {summary_path}")
    print(f"\n[Overall]")
    o = summary["overall"]
    print(f"  AC: {o['AC']:.2f}")
    if o["ER"] is not None:
        print(f"  ER: {o['ER']:.2f}")
        print(f"  EP: {o['EP']:.2f}")


# =========================================================
# 命令行
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="AuthTrace 评测脚本：计算 AC / ER / EP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    export OPENAI_API_KEY="sk-..."
    python judge.py --gold ../data/authtrace.jsonl --predictions preds.jsonl --output results/

预测文件 JSONL 格式:
    {"id": "luxun_q_000001", "answer": "...", "context_pack": [{"doc_id": "...", "text": "..."}]}
        """,
    )
    parser.add_argument("--gold", required=True, help="Gold 标注文件路径 (authtrace.jsonl)")
    parser.add_argument("--predictions", required=True, help="预测结果文件 (JSONL)")
    parser.add_argument("--output", default="./eval_results", help="输出目录 (默认: ./eval_results)")
    parser.add_argument("--model", default="gpt-4o", help="Judge 模型名称 (默认: gpt-4o)")
    parser.add_argument("--workers", type=int, default=4, help="ER/EP 并发 worker 数 (默认: 4)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
