"""HCX-007 as a stage 2 LLM re-ranker that may pick nothing: the no-answer signal of T2-09 (T2-41 S3: from hcx.py).

The model sees the question and the top k_in table passages (numbered), and answers one JSON line
{"picked": [numbers], "reason": "out_of_scope" | "no_item" | null}. Numbers map back to the input keys, so a table id
can never be invented. An empty pick is the no-answer verdict (rerank_stage2 records stage2_picked_n = 0) and
`reason` says why. Period mismatch is not asked: the T2-14 condition filter decides it in code.

The system prompt is rerank/prompts/stage2-hcx-v3.md (package data, read through importlib.resources; the bytes of
the old hcx.SYSTEM constant, tests/test_prompts_bytes.py). HTTP goes through kosis_rag.llm (the HCXClient copy of
Phase 1: thinking.effort, maxCompletionTokens, retries), built from an LLMConfig at the first call. A failed call or
an unreadable reply raises, so rerank_stage2 keeps the stage 1 order and records the error instead of refusing.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from kosis_rag.llm.base import STATUS_OK, LLMClient
from kosis_rag.llm.config import LLMConfig, LLMKeyMissing
from kosis_rag.llm.providers import build_client
from kosis_rag.rerank.constants import (COUNTED_PROMPTS, MAX_PICK, MAX_TOGETHER, MAX_TOKENS, MODEL, PICK_SLACK,
                                        PROMPT_FILE, PROMPT_VERSION, PROMPT_VERSIONS, TOGETHER_PROMPTS)

REASONS = ("out_of_scope", "no_item")


@functools.cache
def system_prompt(name: str = PROMPT_FILE) -> str:
    """The selector's system prompt: rerank/prompts/<name> as UTF-8 text (read once).

    Side effects: reads the package data file (FileNotFoundError when it is missing). Node: rerank2.
    """
    return (resources.files("kosis_rag.rerank") / "prompts" / name).read_text(encoding="utf-8")


def user_message(question: str, passages: list[str]) -> str:
    tables = "\n\n".join(f"[{n}] {p}" for n, p in enumerate(passages, 1))
    return f"질문: {question}\n\n후보 통계표:\n{tables}"


def parse(text: str, n: int) -> tuple[list[int], str | None]:
    """Reply -> (picked numbers within 1..n in reply order, reason). Raises ValueError when no JSON object is found."""
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON in reply: {text[:80]!r}")
    data, _ = json.JSONDecoder().raw_decode(text, start)  # the first object; the model sometimes repeats it
    picked = [int(x) for x in data.get("picked") or [] if str(x).isdigit() and 1 <= int(x) <= n]
    picked = list(dict.fromkeys(picked))[:MAX_PICK]
    reason = data.get("reason")
    return picked, (reason if not picked and reason in REASONS else None)


def parse_together(text: str, picked: list[int]) -> list[int]:
    """The reply's "together" numbers (T2-47, prompt v4m), or [] (= one table).

    Kept only when every check passes: a list of 2..MAX_TOGETHER integers, no repeats, all of them in `picked` (the
    numbers parse already kept). One wrong number drops the whole list: part of it would be a set the model did
    not mean. Never raises: a reply parse accepted has a JSON object; anything else is [].
    """
    start = text.find("{")
    try:
        data, _ = json.JSONDecoder().raw_decode(text, start) if start >= 0 else ({}, 0)
    except ValueError:
        return []
    raw = data.get("together") if isinstance(data, dict) else None
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_TOGETHER:
        return []
    if not all((isinstance(x, int) and not isinstance(x, bool)) or (isinstance(x, str) and x.isdigit()) for x in raw):
        return []
    numbers = [int(x) for x in raw]
    if len(set(numbers)) != len(numbers) or not set(numbers) <= set(picked):
        return []
    return numbers


def _numbers(raw: Any, n: int) -> list[int]:
    """The candidate numbers of a JSON list: integers or digit strings within 1..n, first mention kept, the rest
    dropped; [] for anything but a list."""
    texts = [str(x).strip() for x in raw] if isinstance(raw, list) else []
    return list(dict.fromkeys(int(t) for t in texts if t.isdecimal() and 1 <= int(t) <= n))


def parse_counted(text: str, n: int) -> tuple[list[int], str | None, list[int]]:
    """A counted reply (T3-81, prompt v6m) -> (picked, reason, together); the model neither counts nor sorts.

    The reply is {"fit": [numbers], "conditions": [{"name", "has": [numbers]}, ...], "reason", "together", ...}. Picked
    are fit numbers, most conditions held first, the smaller number (the stage 1 order) first among equals; a table
    more than PICK_SLACK conditions behind the best is left out unless the reply reads it together. At most MAX_PICK,
    the together tables kept first. Conditions with the same name are one condition; an unreadable one holds no table.
    Without conditions the fit tables keep the stage 1 order. `reason` is read only when fit is [].
    Raises ValueError (the caller keeps the stage 1 order) when the reply holds no JSON object, "fit" is not a list, or
    fit names candidates but none of them exists: that is an unreadable reply, not a no-answer verdict.
    """
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON in reply: {text[:80]!r}")
    data, _ = json.JSONDecoder().raw_decode(text, start)
    raw, fit = data.get("fit"), _numbers(data.get("fit"), n)
    if not isinstance(raw, list) or (raw and not fit):
        raise ValueError(f"unreadable fit in reply: {text[:80]!r}")
    if not fit:
        reason = data.get("reason")
        return [], (reason if reason in REASONS else None), []
    held: dict[Any, set[int]] = {}
    conditions = data.get("conditions")
    for i, condition in enumerate(conditions if isinstance(conditions, list) else []):
        if isinstance(condition, dict):
            name = str(condition.get("name") or "").strip()
            held.setdefault(name or i, set()).update(_numbers(condition.get("has"), n))
    count = {k: sum(k in tables for tables in held.values()) for k in fit}
    ranked = sorted(fit, key=lambda k: (-count[k], k))
    together = parse_together(text, fit)
    others = [k for k in ranked if k not in together and count[k] >= count[ranked[0]] - PICK_SLACK]
    chosen = {*together, *others[: MAX_PICK - len(together)]}
    return [k for k in ranked if k in chosen], None, together


@dataclass
class HcxResult:
    keys: list[str]  # picked tables, most direct first
    calls: int = 1
    usage: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None  # why nothing was picked
    together: list[str] = field(default_factory=list)  # T2-47: picked tables to read together (v4m), else []


@dataclass
class HcxSelector:
    """select(question, keys) -> HcxResult. `text_of` maps a table key to the passage sent for it, or is a function
    (key, question) -> passage when the passage depends on the question (T3-81, prompt v6m).

    thinking: HCX-007 thinking.effort (None: config.thinking, or "none" without a config). client: the LLM client
    (tests pass a fake); None = built from `config` at the first call (provider hcx: HCXClient with model
    config.model, max_tokens MAX_TOKENS[thinking] unless config.max_tokens is set, temperature 0 unless set).
    prompt_version (T2-47): rerank/prompts/stage2-hcx-<version>.md; v4m also asks for "together", and v6m (T3-81) for
    the tables per condition, which parse_counted counts and ranks.
    """

    text_of: dict[str, str] | Callable[[str, str], str]
    thinking: str | None = None
    client: LLMClient | None = None  # replaced by a fake in tests
    config: LLMConfig | None = None
    prompt_version: str = PROMPT_VERSION

    def __post_init__(self) -> None:
        if self.prompt_version not in PROMPT_VERSIONS:
            raise ValueError(f"unknown STAGE2_PROMPT {self.prompt_version!r}; known: {', '.join(PROMPT_VERSIONS)}")
        if self.thinking is None:
            self.thinking = self.config.thinking if self.config is not None else "none"
        if self.thinking not in MAX_TOKENS:
            raise ValueError(f"unknown HCX_THINKING {self.thinking!r}; known: {', '.join(MAX_TOKENS)}")

    def _client(self) -> Any:
        if self.config is None:
            raise LLMKeyMissing("HcxSelector needs client= or config= (an LLMConfig with api_key)")
        c = self.config
        return build_client(c.model_copy(update={
            "thinking": self.thinking, "max_tokens": MAX_TOKENS[self.thinking] if c.max_tokens is None else c.max_tokens,
            "temperature": 0.0 if c.temperature is None else c.temperature}))

    def __call__(self, question: str, keys: list[str]) -> HcxResult:
        if not keys:
            return HcxResult(keys=[], calls=0)
        self.client = self.client or self._client()
        prompt = system_prompt(PROMPT_FILE if self.prompt_version == PROMPT_VERSION
                               else f"stage2-hcx-{self.prompt_version}.md")
        text_of = self.text_of
        passages = [text_of(k, question) for k in keys] if callable(text_of) else [text_of[k] for k in keys]
        result = self.client.generate(prompt, user_message(question, passages))
        if result.status != STATUS_OK:
            model = getattr(self.client, "model", self.config.model if self.config is not None else MODEL)
            raise RuntimeError(f"{model} call failed ({result.status}): {result.error}")
        if self.prompt_version in COUNTED_PROMPTS:
            picked, reason, together = parse_counted(result.text, len(keys))
        else:
            picked, reason = parse(result.text, len(keys))
            together = parse_together(result.text, picked) if self.prompt_version in TOGETHER_PROMPTS else []
        return HcxResult(keys=[keys[i - 1] for i in picked], calls=result.attempts, usage=dict(result.usage or {}),
                         reason=reason, together=[keys[i - 1] for i in together])
