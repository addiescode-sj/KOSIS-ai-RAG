"""T3-81 (stage 2 prompt v6m): the reply is counted and ranked by code, cards depend on the question, and only v6m
requests ask for no thinking and 1024 tokens. Made-up tables and replies; no API (Phase 1 MockClient)."""

import json

import pytest

from kosis_chat.llm.model import MockClient
from kosis_rag.adapters.loader import load_resources
from kosis_rag.llm.config import LLMConfig
from kosis_rag.llm.openai import OpenAIClient
from kosis_rag.rerank import hcx, selectors
from kosis_rag.rerank.constants import CARD_PROMPTS, PROMPT_VERSIONS, QUESTION_CARD_PROMPTS, TOGETHER_PROMPTS
from kosis_rag.schemas.catalog import TableClass, TableRecord
from kosis_rag.schemas.common import TableInfo
from kosis_rag.schemas.resources import IndexSpec, SearchOptions
from kosis_rag.shared import tabletext as text

pytestmark = pytest.mark.offline


def reply(fit, *has, reason=None, together=None):
    conditions = [{"name": f"c{i}", "has": h} for i, h in enumerate(has)]
    return json.dumps({"indicators": ["x"], "fit": fit, "conditions": conditions, "reason": reason, "together": together})


def record(key="101_DT_A", classes=()):
    info = TableInfo(key=key, org_id="101", tbl_id=key.split("_", 1)[1], survey_name="가상조사", organization="가상",
                     table_name="등대지기", period="년", source="api", coverage="A_정상", rows=1, numeric_rows=1,
                     symbol_rows=0, parquet=f"values/{key}.parquet", url="http://kosis.kr/x", menu_path="가상 > 등대지기")
    return TableRecord(info=info, cycle=["Y"], start=2020, end=2030, items=["등대지기"], classes=list(classes))


LONG = [f"업무{c}" for c in "가나다라마바사아자차카타파하"]  # every label starts with the same word
JOBS = TableClass(name="업무별", labels=[*LONG[:7], "유리 닦기", *LONG[7:]])
REGION = TableClass(name="행정구역별", labels=["전국", "서울특별시", "전라남도", "이천시", "이동읍"],
                    levels={"전국": 1, "시도": 2, "시군구": 1, "읍면동": 1})


def test_v6m_is_registered_and_its_prompt_is_at_most_half_of_v5m():
    for known in (PROMPT_VERSIONS, TOGETHER_PROMPTS, CARD_PROMPTS, QUESTION_CARD_PROMPTS):
        assert "v6m" in known
    assert QUESTION_CARD_PROMPTS == {"v6m"}
    v5m, v6m = hcx.system_prompt("stage2-hcx-v5m.md"), hcx.system_prompt("stage2-hcx-v6m.md")
    assert len(v6m) <= len(v5m) / 2
    for word in ('"indicators"', '"fit"', '"conditions"', '"has"', '"reason"', '"together"'):
        assert word in v6m
    assert SearchOptions(stage2="gpt", stage2_prompt="v6m").label(IndexSpec()).endswith("gpt(v6m)")


def test_the_prompt_examples_are_replies_the_parser_reads():
    lines = [x for x in hcx.system_prompt("stage2-hcx-v6m.md").splitlines() if x.startswith("출력: {")]
    assert [hcx.parse_counted(x, 10) for x in lines] == [([8, 7, 10], None, []), ([6, 9, 3, 5], None, [6, 9])]


def test_code_counts_and_ranks_and_ties_keep_the_stage1_order():
    assert hcx.parse_counted(reply([5, 2, 4], [5, 4], [5]), 5) == ([5, 4], None, [])  # 2 holds none: best - 2
    assert hcx.parse_counted(reply([4, 1, 3], [4, 3, 1]), 5)[0] == [1, 3, 4]
    assert hcx.parse_counted(reply([4, 1]), 5)[0] == [1, 4]  # no condition
    assert hcx.parse_counted(reply([7, 6, 5, 4, 3, 2, 1]), 9)[0] == [1, 2, 3, 4, 5]  # MAX_PICK
    assert hcx.parse_counted(reply([2, 3], [3, 1], [1]), 5)[0] == [3, 2]  # a table outside fit is never picked


def test_numbers_are_cleaned():
    assert hcx.parse_counted(reply(["3", 3, 0, 99, True, 1.0, None, "x", [2], 2], ["2", 2, 99]), 5)[0] == [2, 3]
    same = json.dumps({"fit": [1, 2], "conditions": [{"name": "a", "has": [2]}, {"name": " a ", "has": [2]},
                                                     "a", {"name": "b", "has": 1}, {"has": [1]}]})
    assert hcx.parse_counted(same, 2)[0] == [1, 2]  # "a" counts once, so both hold one condition
    assert hcx.parse_counted('{"fit": [2, 1], "conditions": "none"}', 2)[0] == [1, 2]


def test_reason_only_when_no_candidate_fits():
    assert hcx.parse_counted(reply([], reason="no_item"), 3) == ([], "no_item", [])
    assert hcx.parse_counted(reply([], reason="out_of_scope", together=[1, 2]), 3) == ([], "out_of_scope", [])
    assert hcx.parse_counted(reply([], reason="else"), 3) == ([], None, [])
    assert hcx.parse_counted(reply([1], reason="no_item"), 3) == ([1], None, [])


@pytest.mark.parametrize("bad", ["no json", '{"fit": [1', '{"picked": [1]}', '{"fit": 1}', '{"fit": null}', '{"fit": [99]}'])
def test_an_unreadable_reply_raises_so_the_stage1_order_stays(bad):
    with pytest.raises(ValueError):
        hcx.parse_counted(bad, 3)


def test_together_survives_when_only_one_measures_tables_hold_the_conditions():
    # 1-4 hold three conditions, 5 (the other measure) none: outside best - 1, still picked because it is read together
    r = reply([1, 2, 3, 4, 5], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], together=[1, 5])
    assert hcx.parse_counted(r, 6) == ([1, 2, 3, 4, 5], None, [1, 5])
    # over MAX_PICK the together tables stay and the last of the others goes
    r = reply([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], together=[6, 2])
    assert hcx.parse_counted(r, 6) == ([1, 2, 3, 4, 6], None, [6, 2])


@pytest.mark.parametrize("together", [[1], [5, 5], [1, 2, 3, 5], [1, 6], [1, 99], "1,5", None])
def test_an_invalid_together_is_dropped_as_a_whole(together):
    r = reply([1, 2, 3, 5], [1, 2, 3], [1, 2, 3], together=together)
    assert hcx.parse_counted(r, 6) == ([1, 2, 3], None, [])


def test_question_cards_show_the_named_labels_and_other_cards_do_not_change():
    rec = record(classes=[JOBS, REGION])
    plain = text.card_text(rec)
    assert "유리 닦기" not in plain and "질문 지역" not in plain
    card = text.card_text(rec, question="전남에서 업무 중 유리닦기를 하는 등대지기 수")
    assert "업무가, 업무나, 업무다, 업무라, 업무마, …, 유리 닦기, …, 업무타, 업무파, 업무하" in card  # "업무" is in every label
    assert "시군구(1)·읍면동(1) | 질문 지역: 전라남도" in card
    assert text.card_text(rec, question="이동자 수") == plain  # 이동읍 is not named by 이동
    assert text.card_text(rec, question="수도권과 이천시") == plain.replace("읍면동(1)", "읍면동(1) | 질문 지역: 서울특별시, 이천시")


PLACES = ["전국", "합계", "동부", "서울특별시", "광주광역시", "경기도", "전라남도", "경상북도", "제주특별자치도", "수원시",
          "성남시", "광주시", "목포시", "고령군", "상주시", "장수군", "예산군", "달성군", "강화군", "제주시"]


@pytest.mark.parametrize("question, names", [
    ("고령 인구 비율", []), ("상주 인구는 몇 명", []), ("장수 가구의 수", []), ("예산과 강화와 달성", []),  # ordinary words
    ("서울 고령 인구", ["서울특별시"]), ("수원시 고령 인구", ["수원시"]), ("합계 인구와 동부 인구, 전국", []),
    ("고령군 인구", ["고령군"]), ("목포시의 인구", ["목포시"]), ("목포의 인구", []),
    ("전라남도 목포의 인구", ["전라남도", "목포시"]), ("수원시와 성남의 인구", ["수원시", "성남시"]),
    ("수원시, 성남 인구", ["수원시", "성남시"]), ("수원시·고령군", ["수원시", "고령군"]),
    ("광주시 인구", ["광주시"]), ("광주 인구", ["광주광역시"]), ("광주광역시 인구", ["광주광역시"]),
    ("경기도 광주시 인구", ["경기도", "광주시"]), ("경기 광주 인구", ["경기도", "광주시"]), ("제주시 인구", ["제주시"]),
    ("전남 목포 인구", ["전라남도", "목포시"]), ("경기 수원의 인구", ["경기도", "수원시"]),  # right behind a short 시도 name
    ("경북 고령 인구", ["경상북도"]), ("경상북도 상주 인구", ["경상북도"]), ("수원시와 고령 인구", ["수원시"]),
    ("경북 고령군 인구", ["경상북도", "고령군"]), ("전북 장수 가구", []),
    ("서울이랑 경기 비교", ["서울특별시", "경기도"]), ("전남에서는", ["전라남도"]), ("경기엔", ["경기도"]),  # particles
    ("서울까지의 이동", ["서울특별시"]), ("전남지역에서는", ["전라남도"]), ("경기도로", ["경기도"]), ("전남만의", ["전라남도"]),
    ("수원시랑 성남", ["수원시", "성남시"]), ("고령군으로", ["고령군"]), ("목포시부터는", ["목포시"]),
])
def test_a_region_is_named_only_by_a_whole_name_or_right_behind_one(question, names):
    assert text.question_regions(PLACES, question) == names


def test_a_city_name_that_is_no_label_is_read_as_the_sido_unless_it_follows_gyeonggi():
    assert text.question_regions(["광주광역시", "경기도"], "광주시 인구") == ["광주광역시"]
    assert text.question_regions(["광주광역시", "경기도"], "경기도 광주시 인구") == ["경기도"]


@pytest.mark.parametrize("label, question, hit", [
    ("65~69세", "65세 이상 인구", True), ("20~24세", "24세 인구", True), ("7세", "7세와 17세", True),
    ("7세", "17세", False), ("10~14세", "10명 이상", False), ("100세 이상", "인구 100만 도시", False),
    ("10명", "10만 명당 사망자", False), ("10세", "10월 출생", False), ("10%", "10%를 넘는 곳", True), ("10%", "10세", False),
    ("1인", "1인가구", True), ("2020년", "2020~2024년 추이", False), ("2020~2024년", "2020~2024년 추이", False),
    ("24명", "2020~2024년", False), ("200만원", "100만원 이상", False), ("100만", "100만 명당", False),
    ("65", "65세", True), ("5~10년", "10년 거주", True), ("1,500명", "1500명인 곳", True), ("3.5명", "5명", False),
    ("10명", "10명당 사망자", False), ("10명", "10명 당 사망자", False), ("5년", "5년간 변화", False),  # rates and spans
    ("5년 이상", "5년 동안", False), ("3세", "3세대 가구", False), ("3세대 이상", "3세대 이상 가구", True),
    ("65세", "65세 당뇨 환자", True), ("30~34세", "30세 간호사", True), ("10명", "10명당 10명", True),
    ("20~24세", "20대 인구", True), ("25~29세", "20대 인구", True), ("20~29세", "20대 인구", True),  # age groups
    ("30~34세", "20대 인구", False), ("40~44세", "30~50대 인구", True), ("20대", "20대 인구", True),
    ("20~24세", "2020년대 인구", False), ("10~14세", "10대 기업", False), ("20~24세", "20대 도시", False),
])
def test_numbers_overlap_only_with_the_same_unit(label, question, hit):
    labels = [label, "가", "나", "다"]
    assert (0 in text.question_labels(labels, question)) is hit


def test_question_cards_have_a_cap():
    ages = [f"{n}~{n + 1}세" for n in range(10, 80, 2)] + [f"유리 {c}" for c in "가나다라마바사아자차카"] + ["가", "나", "다"]
    card = text.card_text(record(classes=[TableClass(name="값별", labels=ages)]), question="유리")
    assert card.count("유리 ") == text.CARD_MATCHES and "(질문과 겹치는 값 3개 더 있음)" in card
    assert "64~65세" in text.card_text(record(classes=[TableClass(name="값별", labels=ages)]), question="64세 이상")
    assert "20~21세" not in text.card_text(record(classes=[TableClass(name="값별", labels=ages)]), question="2020년 20일")


def test_the_selector_takes_a_dict_or_a_function_of_the_question():
    seen = []

    class Client(MockClient):
        def generate(self, system, user, *args, **kwargs):
            seen.append(user)
            return super().generate(system, user, *args, **kwargs)

    made = hcx.HcxSelector(text_of=lambda key, q: f"{key}/{q}", thinking="none", prompt_version="v6m",
                           client=Client(reply([2, 1], [2], together=[1, 2])))
    out = made("질문", ["a", "b"])
    assert out.keys == ["b", "a"] and out.together == ["a", "b"] and "[1] a/질문" in seen[0]
    made = hcx.HcxSelector(text_of={"a": "표 a"}, thinking="none", client=Client('{"picked": [1], "reason": null}'))
    assert made("질문", ["a"]).keys == ["a"] and "[1] 표 a" in seen[1]


def test_the_loader_gives_v6m_a_card_per_question():
    def made(prompt, stage2="gpt"):
        return load_resources(spec=IndexSpec(), options=SearchOptions(stage2=stage2, stage2_prompt=prompt),
                              records=[record(classes=[JOBS])], dense=object(), bm25=object(), sigungu={"가": ["나"]}).select

    v6m = made("v6m")
    assert "유리 닦기" in v6m.text_of("101_DT_A", "유리 닦기") and "유리 닦기" not in v6m.text_of("101_DT_A", "나이")
    assert made("v5m").text_of == {"101_DT_A": text.card_text(record(classes=[JOBS]))}
    assert made("v6m", "clova").text_of == made("v5m").text_of  # the CLOVA reranker reads a dict


def openai(**kw):
    return LLMConfig(provider="openai", model="m", api_key="k", **kw)


def test_only_v6m_requests_ask_for_no_thinking_and_1024_tokens():
    local = openai(base_url="http://x/v1")
    for version in ("v4", "v4m", "v5m"):
        assert selectors.request_config(local, version) is local
    v6m = selectors.request_config(local, "v6m")
    assert (v6m.reasoning, v6m.max_tokens) == ("off", 1024)
    assert selectors.request_config(openai(), "v6m").reasoning is None  # the OpenAI API does not know the field
    assert selectors.request_config(openai(), "v6m").max_tokens == 1024
    given = openai(base_url="http://x/v1", reasoning="low", max_tokens=8192)
    assert selectors.request_config(given, "v6m") is given
    assert selectors.request_config(openai(base_url="http://x/v1", max_tokens=300), "v6m").max_tokens == 300


def test_both_factories_send_them():
    gpt = selectors.gpt({}, openai(base_url="http://x/v1"), "v6m")
    assert isinstance(gpt.client, OpenAIClient) and gpt.client.max_tokens == 1024 and gpt.client.config.reasoning == "off"
    assert selectors.gpt({}, openai(base_url="http://x/v1"), "v5m").client.max_tokens == 512

    def body(version, **kw):
        return selectors.hcx({}, LLMConfig(provider="hcx", model="HCX-007", api_key="k", **kw), version)._client()._body("s", "u")

    assert (body("v6m")["maxCompletionTokens"], body("v6m")["thinking"]) == (1024, {"effort": "none"})
    assert body("v5m")["maxCompletionTokens"] == 512
    assert body("v6m", max_tokens=700)["maxCompletionTokens"] == 700
    assert body("v6m", thinking="low")["maxCompletionTokens"] == 5120  # thinking on: the cap that leaves room
