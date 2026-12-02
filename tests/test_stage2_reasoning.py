"""T3-74 2차 리랭커 추론 단계(LLMConfig.reasoning): 요청에 실리는 값과 답 글 정리. 오프라인 테스트(가짜 값)."""

import pytest

from kosis_rag.llm.config import LLMConfig
from kosis_rag.llm.openai import answer_text, reasoning_body


def test_nothing_is_sent_without_a_level():
    assert LLMConfig(provider="openai", model="m").reasoning is None
    assert reasoning_body(None) == {}


def test_levels():
    assert reasoning_body("off") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert reasoning_body("low") == {"chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}}
    with pytest.raises(ValueError):
        reasoning_body("high")


def test_answer_text_drops_a_thinking_block():
    assert answer_text('<think>표 {1}과 2를 비교</think>\n{"picked": [2]}') == '{"picked": [2]}'
    assert answer_text('{"picked": []}') == '{"picked": []}'
    assert answer_text(None) == ""
