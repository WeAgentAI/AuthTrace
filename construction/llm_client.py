#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generic LLM client abstraction for AuthTrace construction pipeline.

This module provides a unified LLM interface used across all pipeline steps.
Users should configure their own API endpoint and credentials via environment
variables or by subclassing LLMClient.

Environment variables:
    LLM_BASE_URL: OpenAI-compatible API base URL
    LLM_API_KEY: API key (default: "EMPTY")
    LLM_MODEL: Model name to use
"""

import os
import re
import time
import json
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class LLMClient:
    """
    OpenAI-compatible LLM client.

    Supports any OpenAI-API-compatible endpoint (e.g., vLLM, TGI, OpenAI, etc.).
    Configure via environment variables or constructor parameters.
    """

    def __init__(self, config: Dict[str, Any]):
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            )

        self.model_name = config.get("model_name") or os.environ.get("LLM_MODEL", "")
        self.base_url = config.get("base_url") or os.environ.get("LLM_BASE_URL", "")
        self.api_key = config.get("api_key") or os.environ.get("LLM_API_KEY", "EMPTY")

        if not self.base_url:
            raise ValueError(
                "LLM base URL is required. Set LLM_BASE_URL environment variable "
                "or pass 'base_url' in config."
            )

        if not self.model_name:
            raise ValueError(
                "LLM model name is required. Set LLM_MODEL environment variable "
                "or pass 'model_name' in config."
            )

        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.temperature = config.get("temperature", 0.0)
        self.max_tokens = config.get("max_tokens", 4096)
        self.top_p = config.get("top_p", 1.0)

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """
        Generate a response from the LLM.

        Args:
            prompt: User message content.
            system_prompt: Optional system message.

        Returns:
            Model response text.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            stream=False,
        )

        return response.choices[0].message.content.strip()


def create_llm_client(config: Dict[str, Any]) -> LLMClient:
    """Factory function to create an LLM client from config."""
    return LLMClient(config)


def generate_with_retries(
    client: LLMClient,
    prompt: str,
    system_prompt: str = "",
    max_retries: int = 4,
    retry_base_seconds: float = 2.0,
    retry_max_seconds: float = 300.0,
) -> str:
    """
    Call LLM with exponential backoff retry.

    Args:
        client: LLM client instance.
        prompt: User prompt text.
        system_prompt: Optional system prompt.
        max_retries: Maximum number of retry attempts.
        retry_base_seconds: Initial retry delay in seconds.
        retry_max_seconds: Maximum retry delay in seconds.

    Returns:
        Model response text.
    """
    last_exc = None

    for attempt in range(1, max_retries + 1):
        try:
            return client.generate(prompt=prompt, system_prompt=system_prompt)
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            retryable = any(k in msg for k in [
                "429", "too many requests", "rate limit",
                "timeout", "connection", "server error",
                "502", "503", "500",
            ])

            if not retryable or attempt >= max_retries:
                raise

            wait = min(retry_max_seconds, retry_base_seconds * (2 ** (attempt - 1)))
            print(
                f"[RETRY] attempt={attempt}/{max_retries}, "
                f"wait={wait:.0f}s, error={exc}"
            )
            time.sleep(wait)

    raise RuntimeError(f"LLM failed after {max_retries} attempts: {last_exc}")


def safe_json_loads(text: str) -> Optional[Dict[str, Any]]:
    """
    Attempt to parse JSON from LLM output, handling markdown fences.

    Args:
        text: Raw LLM output text.

    Returns:
        Parsed JSON dict, or None if parsing fails.
    """
    text = text.strip()

    # Try to extract from markdown code fence
    m = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    else:
        m = re.search(r"(\{.*\})", text, flags=re.S)
        if m:
            text = m.group(1)

    try:
        return json.loads(text)
    except Exception:
        return None


def extract_json_block(text: str) -> str:
    """
    Extract JSON object or array from text, handling fences and fallbacks.

    Args:
        text: Raw text that may contain JSON.

    Returns:
        Extracted JSON string.

    Raises:
        ValueError: If no JSON structure is found.
    """
    text = text.strip()

    # Check for fenced code blocks
    fenced = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S | re.I)
    if fenced:
        return fenced[0].strip()

    # Find first { or [
    start_obj = text.find("{")
    start_arr = text.find("[")
    starts = [x for x in [start_obj, start_arr] if x != -1]

    if not starts:
        raise ValueError("No JSON start character found in text")

    start = min(starts)

    # Try parsing from end backwards to find valid JSON
    for end in range(len(text), start, -1):
        chunk = text[start:end].strip()
        try:
            json.loads(chunk)
            return chunk
        except Exception:
            continue

    return text[start:].strip()


def try_parse_json(text: str) -> Any:
    """
    Robust JSON parsing with multiple fallback strategies.

    Args:
        text: Raw text containing JSON.

    Returns:
        Parsed JSON object.

    Raises:
        ValueError: If all parsing strategies fail.
    """
    raw = extract_json_block(text)

    # Normalize smart quotes
    normalized = (
        raw.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )

    for candidate in [raw, normalized]:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError("JSON parsing failed after all strategies")
