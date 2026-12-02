"""T2-48 (stage 2 prompt v5m): the prompt file loads, its reply is read by the same parser, cards are short."""

import json

from kosis_rag.rerank import hcx
from kosis_rag.rerank.constants import CARD_PROMPTS, PROMPT_VERSIONS, TOGETHER_PROMPTS


def test_v5m_is_a_known_card_prompt_with_together():
    assert "v5m" in PROMPT_VERSIONS and "v5m" in TOGETHER_PROMPTS and "v5m" in CARD_PROMPTS
    assert "v4" not in CARD_PROMPTS and "v4m" not in CARD_PROMPTS


def test_prompt_file_loads_and_names_the_output_fields():
    text = hcx.system_prompt("stage2-hcx-v5m.md")
    for word in ('"indicators"', '"conditions"', '"fit"', '"picked"', '"reason"', '"together"'):
        assert word in text


def test_parser_ignores_the_checking_fields():
    reply = json.dumps({"indicators": ["a", "b"], "conditions": ["2023년"], "fit": [{"n": 2, "has": 1}, {"n": 3, "has": 1}],
                        "picked": [3, 2], "reason": None, "together": [3, 2]}, ensure_ascii=False)
    picked, reason = hcx.parse(reply, 5)
    assert picked == [3, 2] and reason is None
    assert hcx.parse_together(reply, picked) == [3, 2]


def test_empty_pick_keeps_its_reason():
    reply = '{"indicators": ["x"], "conditions": [], "fit": [], "picked": [], "reason": "no_item", "together": null}'
    assert hcx.parse(reply, 3) == ([], "no_item")
