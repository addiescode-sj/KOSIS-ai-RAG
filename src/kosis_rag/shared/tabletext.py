"""Table text for the fine-tuned search models (T2-06, T2-07): one place for training (min `lab/`) and serving.
(T2-41 S1: from text.py, plus region_summary / sido_names / SIDO_SHORT from index.py.)

A model only works as measured when it sees the text it was trained on, so every format is named, the name is stored
with the vector collection (doc_format) and next to the weights, and a rule change means a new name and new training.
Every rule is a text pattern applied the same way to all tables (no table-specific fixes).

- "n2-L60": surface rules from the lab (min `lab/normalize_text.py`, KOS-88): the table name without its region tail
  and trailing brackets, "성/연령별" spelled out, "15세이상" -> "15세 이상", item units dropped, menu path tails, and
  label lists longer than 60 summarized. The first fine-tunings (plans 29, 43) used it. Default again since
  2026-11-03: the search, its weights and the re-ranker use this text (plans/T2-06.md, docs/reports/t2-06-n3-text-dropped.md).
- "n3-L60" (deprecated 2026-11-03, kept only to read collections and weights built on it): n2 plus what the master
  rules know (T2-27 roles, T2-30 vocab, T2-25 region summary): what the table counts ("세는 대상"), its breakdowns
  as standard keys ("분류"), its units, and region classes as level counts instead of place names. Trained and
  measured against n2 it found the right family as well but picked the wrong sibling more often (the added lines are
  the same for tables that share a name), so do not build or train on it. The roles / vocab / levels themselves stay:
  the condition filters (kosis_rag.shared.filters, query) read them from the record, not from this text.

    build_doc(record, fmt) -> {"key", "embed_text" (embedding / re-ranker passage), "bm25_text" (full text), "fields"}
    norm_query(question) -> the question with the same surface rules (both formats)
"""

from __future__ import annotations

import re
from typing import Any

from kosis_rag.schemas.catalog import TableRecord
from kosis_rag.schemas.resources import IndexSpec
from kosis_rag.shared.vocab import REGION_LEVELS, REGION_WORDS, SIDO_LABELS

MAX_LABELS = 60  # longer label lists are summarized in the embedding text
FORMATS = ("n2-L60", "n3-L60")
DOC_FORMAT = "n2-L60"  # default for new collections and training
DEPRECATED = frozenset({"n3-L60"})  # readable, not for new collections or training

GEO = r"(전국|시도|시군구|읍면동|동읍면|행정구역)"
GEO_TAIL = re.compile(r"\s*(?:-|–|/)\s*" + GEO + r"\s*$")
NUM_UNIT = re.compile(r"(\d+)\s*(세|년|명|인|개월|시간|분|㎡)\s*(이상|이하|미만|초과|전|후)")
YEAR_RANGE = re.compile(r"^\s*\d{4}\s*년?\s*([~∼-]\s*\d{4}\s*년?)?\s*$")
TRAILING_PAREN = re.compile(r"\s*\(([^()]*)\)\s*$")
TARGET_WORD = re.compile(r"\d+\s*세|\d+\+|가구|인구|내국인|외국인|주거전용|영업겸용")  # who is counted
BASIS = re.compile(r"\d{4}\s*년?\s*~|~\s*\d{4}|단위|기준|총액|순위|응답")  # how it is counted
UNIT_SUFFIX = re.compile(r"\s*\((명|가구|호|%|세|개|건|원|천원|백만원|㎡|년|개월|회|일|시간|분|천명|천가구)\)\s*$")
CYCLE = {"Y": "연", "H": "반기", "Q": "분기", "M": "월", "D": "일", "F": "다년(5년 등)", "IR": "부정기"}


# region summary of a table's region classes (T2-25; T2-41 S1: from index.py, used by n3 text and index.to_document)
SIDO_SHORT = {
    "서울특별시": "서울", "부산광역시": "부산", "대구광역시": "대구", "인천광역시": "인천", "광주광역시": "광주",
    "대전광역시": "대전", "울산광역시": "울산", "세종특별자치시": "세종", "경기도": "경기", "강원도": "강원",
    "강원특별자치도": "강원", "충청북도": "충북", "충청남도": "충남", "전라북도": "전북", "전북특별자치도": "전북",
    "전라남도": "전남", "경상북도": "경북", "경상남도": "경남", "제주특별자치도": "제주", "제주도": "제주",
}


def sido_names(labels: list[str]) -> list[str]:
    """The 시도 in a label list, in the short form questions use (서울특별시 -> 서울); old and new names merge."""
    return list(dict.fromkeys(SIDO_SHORT[label] for label in labels if label in SIDO_SHORT))


def region_summary(levels: dict[str, int], sido: list[str] | None = None) -> str:
    """{'전국': 1, '시도': 17, '시군구': 250} -> '전국·시도(17)·시군구(250)'; with sido: '시도(17: 서울, 부산, …)'."""
    parts = []
    for lv in REGION_LEVELS:
        if lv not in levels:
            continue
        if lv == "전국":
            parts.append(lv)
        elif lv == "시도" and sido:
            parts.append(f"{lv}({levels[lv]:,}: {', '.join(sido)})")
        else:
            parts.append(f"{lv}({levels[lv]:,})")
    return "·".join(parts)


def _unify(s: str) -> str:
    """Trim, single spaces, one form for wave dash and middle dot, "15세이상" -> "15세 이상"."""
    t = re.sub(r"\s+", " ", s.replace("　", " ")).strip().replace("∼", "~").replace("∙", "·")
    return NUM_UNIT.sub(r"\1\2 \3", t)


def norm_query(question: str) -> str:
    """Same surface rules on the question side, so "15세이상" in a query meets "15세 이상" in the index."""
    return _unify(question)


def norm_name(name: str) -> tuple[str, dict[str, str]]:
    """Table name -> (normalized name, {지역 수준, 대상, 기간, 기준}) taken off its tail."""
    s, fields = _unify(name), {}
    m = GEO_TAIL.search(s)
    if m:  # "… - 시군구": the region level is a field, not part of the name
        fields["지역 수준"] = "읍면동" if m.group(1) == "동읍면" else m.group(1)
        s = s[: m.start()]
    s = NUM_UNIT.sub(r"\1\2 \3", s)
    if s.count("(") > s.count(")") and re.search(r"\([^()]*$", s):  # source name lost its closing paren
        s += ")"
    target, period, basis = [], [], []
    while m := TRAILING_PAREN.search(s):  # only trailing parens; parens glued to a word stay with it
        inner = NUM_UNIT.sub(r"\1\2 \3", m.group(1).strip())
        if YEAR_RANGE.match(inner):
            period.insert(0, inner)
        elif all(TARGET_WORD.search(p) for p in inner.split(",")):  # "15세 이상", "20세 이상, 일반가구"
            target.insert(0, inner)
        elif BASIS.search(inner):  # "발생기준", "1년 단위", "2023~"
            basis.insert(0, inner)
        else:  # "그 외 연도", "출생,사망,혼인,이혼": part of the name, and nothing left of it peels off
            break
        s = s[: m.start()]
    if period:
        fields["기간"] = ", ".join(period)
    if basis:
        fields["기준"] = ", ".join(basis)
    if target:
        fields["대상"] = ", ".join(target)
    if "/" in s:  # "성/연령별 인구" -> "성별 연령별 인구"
        parts = [p.strip() for p in s.split("/") if p.strip()]
        last = parts[-1]
        m2 = re.match(r"^(.*?별)\s*(\S.*)$", last) if "별" in last else None  # "연령별 인구" or glued "유형별인구"
        if m2:
            head, subject = m2.group(1), m2.group(2)
        else:  # last part names the subject only ("5년 전 거주지 이동 인구"): keep it, no 별 added
            head, subject = None, last
        if any(" 및 " in d for d in parts[:-1]):  # "A 및 B보유/이용현황별": the slash joins two words of one category
            s = "·".join(parts)
        else:
            dims = ["성별" if d == "성" else d for d in [*parts[:-1], *([head] if head else [])]]
            s = " ".join(d if d.endswith("별") else d + "별" for d in dims) + (f" {subject}" if subject else "")
    return s.strip(), fields


def norm_label(label: str) -> str:
    return _unify(label)


def norm_item(item: str) -> str:
    s = UNIT_SUFFIX.sub("", _unify(item))  # the unit is already in the record's unit
    return s.replace("_", " ").strip()  # "내국인_남자" -> "내국인 남자"


def _menu_tails(rec: dict[str, Any]) -> list[str]:
    """Last two steps of every menu path: tells apart tables that share a name."""
    name = rec["info"]["table_name"].strip()
    tails = []
    for p in rec.get("menu_paths", []):
        steps = [x.strip() for x in p.split(" > ") if x.strip()]
        if steps and steps[-1] == name:  # the path usually ends with the table name itself
            steps = steps[:-1]
        if steps:
            tails.append(" > ".join(steps[-2:]))
    return list(dict.fromkeys(tails))


def _dimension_names(dims: list[str]) -> list[str]:
    """Breakdowns as standard keys (vocab.py) where known, else as the table names them."""
    from kosis_rag.shared.vocab import dimension_keys

    out: list[str] = []
    for d in dims:
        out += dimension_keys(d) or [d]
    return list(dict.fromkeys(x for x in out if x))


def _units(rec: TableRecord) -> list[str]:
    """Known units of the table: its own unit, then the units its item names end with ("혼인건수 (건)")."""
    from kosis_rag.shared.vocab import unit_key

    found = [rec.unit] + [m.group(1) for i in rec.items if (m := TRAILING_PAREN.search(i))]
    return list(dict.fromkeys(u for u in map(unit_key, found) if u))


def build_doc(record: TableRecord | dict[str, Any], fmt: str = DOC_FORMAT, max_items: int = 30) -> dict[str, Any]:
    """One table -> embedding / re-ranker passage, full BM25 text and the fields peeled off its name."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown text format {fmt!r}; known: {', '.join(FORMATS)}")
    if not isinstance(record, TableRecord):
        record = TableRecord.model_validate(record)
    rec = record.model_dump()
    n3 = fmt.startswith("n3")
    max_labels = int(fmt.rsplit("-L", 1)[1])
    info = rec["info"]
    name, fields = norm_name(info["table_name"])
    items = list(dict.fromkeys(i for i in map(norm_item, rec.get("items", [])) if i))
    classes = [(_unify(c["name"]), list(dict.fromkeys(norm_label(x) for x in c["labels"] if x.strip())), c.get("levels"))
               for c in rec.get("classes", [])]
    cycle = "·".join(CYCLE.get(c, c) for c in rec.get("cycle", []))
    head = [f"통계표: {name}"]
    roles: list[str] = []
    if n3:
        from kosis_rag.shared.roles import table_roles

        measure, dims = table_roles(record)
        if measure:
            roles.append(f"세는 대상: {_unify(measure)}")
        if names := _dimension_names(dims):
            roles.append("분류: " + "·".join(names))
    head += roles
    head.append(f"조사: {info['survey_name']} ({info['organization']})")
    if rec.get("topic"):
        head.append(f"주제: {rec['topic']}")
    head += [f"분류 경로: {t}" for t in _menu_tails(rec)]
    if rec.get("start") is not None:
        span = str(rec["start"]) if rec["start"] == rec["end"] else f"{rec['start']}~{rec['end']}"
        head.append(f"수록기간: {span}" + (f", 주기 {cycle}" if cycle else ""))
    head += [f"{k}: {v}" for k, v in fields.items()]

    embed = list(head)
    if items:
        more = f" 외 {len(items) - max_items}개" if len(items) > max_items else ""
        embed.append("항목: " + ", ".join(items[:max_items]) + more)
    if n3 and (units := _units(record)):
        embed.append("단위: " + ", ".join(units))
    for cname, labels, levels in classes:
        if n3 and levels:  # region class: which levels it covers, not hundreds of place names
            embed.append(f"{cname}: 지역 단위 {region_summary(levels)}")
        elif max_labels and len(labels) > max_labels:  # long lists (mostly 읍면동) would drown the topic
            embed.append(f"{cname}: {len(labels)}개 (예: {', '.join(labels[:5])})")
        else:
            embed.append(f"{cname}: {', '.join(labels)}")
    bm25 = [*head, info["table_name"], rec.get("table_name_en") or "", *items,
            *(f"{c} {' '.join(ls)}" for c, ls, _ in classes)]
    return {
        "key": info["key"],
        "embed_text": "\n".join(embed),
        "bm25_text": " ".join(p for p in bm25 if p),
        "fields": {**fields, "name": name, "format": fmt},
    }


CARD_ITEMS = 12  # item names a card lists
CARD_LABELS = 8  # labels a card lists per category
CARD_MATCHES = 8  # question cards: labels the question names that a category shows on top of CARD_LABELS
CARD_REGIONS = 4  # question cards: the question's region names a region category lists
JOINERS = ("이랑", "랑", "하고", "과", "와")  # "수원시와 성남": the next name is in a list with this one
PARTICLES = (*JOINERS, "에서는", "에서", "에는", "엔", "으로", "로", "까지", "부터", "지역", "보다", "별로", "별",
             "은", "는", "이", "가", "의", "에", "도", "만", "을", "를")
PLACE_ENDINGS = ("시", "군", "구", "읍", "면", "동", "리")  # what a region label below 시도 ends with
# 시 / 군 names that without that ending are also everyday Korean words a question about people may put right behind a
# place name ("경북 고령 인구" = the aged, "전남 상주 인구" = residents): longevity, budget, attainment, strengthening,
# glory, repaying a favour, shouting, progress, embarrassment, copper, Mars, nutrition, granting. A fact about the
# language, not about a table; these are read as places only by the whole name ("고령군")
WORD_NAMES = frozenset("고령 상주 장수 예산 달성 강화 영광 보은 고성 진도 무안 구리 화성 영양 부여".split())


def _joined(s: str) -> str:
    """Lower case, "1,000" as "1000" (both sides of a label / question comparison)."""
    return re.sub(r"(?<=\d),(?=\d)", "", s).lower()


# a number or a range ("65", "20~24") and the unit right behind it ("세", "인", "%"); 이상 / 미만 ... is not a unit
NUMBER = re.compile(r"(\d+(?:\.\d+)?)(?:\s*[~-]\s*(\d+(?:\.\d+)?))?(개월|시간|분기|(?!이상|이하|미만|초과)[가-힣%㎡])?")
SCALES = frozenset("십백천만억조")  # "100만", "10만 명당": an amount or a rate, never one label's number
YEAR = re.compile(r"(?:19|20)\d\d")
# behind a number and its unit: a rate, a length of time ("10명당", "5년간", "3년 동안"); not "65세 당뇨", "30세 간호사"
PER_OR_SPAN = re.compile(r"당|간|동안|\s+(?:동안|[당간](?![가-힣]))")
NOT_AGES = re.compile(r"\s*(?:도시|기업|그룹|품목|산업|업종|국|강|범죄|은행)")  # "10대 기업" (the list phase 1 uses)


def _other_unit(s: str, unit: str, end: int) -> bool:
    """What follows the number and unit that end at `end` makes them something else: "10명당", "5년간", "3세대"."""
    return bool(PER_OR_SPAN.match(s, end)) or (unit.endswith("세") and s.startswith("대", end))


def _numbers(s: str, decades: bool = False) -> set[tuple[str, str]]:
    """(number, unit) pairs of a text; a range gives both ends with its unit ("20~24세" -> 20세, 24세). Scaled numbers,
    years, alone or as a range ("2020~2024년"), rates, lengths of time and 세대 are left out.

    decades (questions): an age group also gives the ages its five- and ten-year labels start and end with
    ("20대" -> 20, 24, 25, 29세; "20~30대" each group of the range).
    """
    found: set[tuple[str, str]] = set()
    for m in NUMBER.finditer(s):
        numbers, unit = [x for x in m.group(1, 2) if x], m[3] or ""
        if (unit in SCALES or _other_unit(s, unit, m.end())
                or (unit in ("", "년") and any(YEAR.fullmatch(x) for x in numbers))):
            continue
        found |= {(x, unit) for x in numbers}
        if decades and unit == "대" and all(re.fullmatch("[1-9]0", x) for x in numbers) and not NOT_AGES.match(s, m.end()):
            for start in range(int(numbers[0]), int(numbers[-1]) + 10, 10):
                found |= {(str(start + k), "세") for k in (0, 4, 5, 9)}
    return found


def _shared_pieces(label: str, question: str, numbers: set[tuple[str, str]]) -> set[str]:
    """What a label's words share with the question: a number with the same unit (a label number without a unit, 2+
    digits, meets any unit), else the longest beginning (2+ letters) of a word that the question holds.
    `numbers` = the question's _numbers."""
    bare = {x for x, _ in numbers}
    pieces = {x + unit for x, unit in _numbers(label) if ((x, unit) in numbers if unit else len(x) > 1 and x in bare)}
    for word in re.findall(r"[가-힣a-z]{2,}", re.sub(r"\d[\d.]*[가-힣%㎡]*", " ", label)):  # not "만원" of "200만원"
        size = next((k for k in range(len(word), 1, -1) if word[:k] in question), 0)
        if size:
            pieces.add(word[:size])
    return pieces


def question_labels(labels: list[str], question: str) -> list[int]:
    """Positions of the labels that share letters with the question, best match first (T3-81).

    A label the question holds whole (spaces aside) comes first, then the longer shared pieces. A piece more than half
    of the labels share ("가구" in a household size list) says nothing about one of them and is not counted.
    A label that is only a year, a year range or a bare (scaled) number is not looked for as a whole.
    """
    q = _joined(_unify(question))
    compact = q.replace(" ", "")
    numbers = _numbers(q, decades=True)
    texts = [_joined(x) for x in labels]
    pieces = [_shared_pieces(t, q, numbers) for t in texts]
    common = {p for p in set().union(*pieces) if sum(p in found for found in pieces) > len(labels) / 2}
    scores: dict[int, int] = {}
    for i, t in enumerate(texts):
        whole = t.replace(" ", "")
        plain = YEAR_RANGE.match(t) or re.fullmatch(r"[\d.]+[십백천만억조]*", whole)
        held = len(whole) > 1 and not plain and whole in compact
        if held and whole[0].isdigit():  # "7세" is not in "17세", "10명" not in "10명당"
            spaced = re.compile(r"(?<![\d.])" + r"\s*".join(map(re.escape, whole)))
            held = any(not _other_unit(q, whole, m.end()) for m in spaced.finditer(q))
        score = sum(len(p) for p in pieces[i] - common) + (100 if held else 0)
        if score:
            scores[i] = score
    return sorted(scores, key=lambda i: (-scores[i], i))


def question_regions(labels: list[str], question: str) -> list[str]:
    """The region labels the question names (T3-81): 시도 by any of its names or a wide name (서울, 전남, 수도권), other
    regions by the label's last word. Names are whole words, particles aside; a label that does not end like a region
    ("합계", "동부") is never named.

    시 / 군 without that ending (목포) count only right behind another region name: after a 시도 ("전남 목포") or in a
    list after a 시도 or a whole name ("수원시와 성남"); never the everyday words of WORD_NAMES ("경북 고령 인구").
    A word that is a label itself is not also read as a 시도 (광주시, 제주시), and 광주 after 경기 is the city.
    """
    lasts = [(label, label.split()[-1]) for label in labels if label.strip() and label not in REGION_LEVELS]
    places = {last for label, last in lasts
              if label not in SIDO_LABELS and len(last) > 1 and last.endswith(PLACE_ENDINGS)}
    words: set[str] = set()
    short: set[str] = set()
    sido: set[str] = set()
    before, end = "", 0  # the token before this one, and where it ended
    for m in re.finditer(r"[가-힣]+", question):
        token, gap = m.group(), question[end: m.start()]
        forms = {token}
        for _ in range(2):  # "서울까지의": two particles
            forms |= {w[: -len(p)] for w in forms for p in PARTICLES if w.endswith(p)}
        words |= forms
        joiner = next((j for j in JOINERS if before.endswith(j)), "") if gap.isspace() else ""
        name = before.removesuffix(joiner)
        listed = bool(joiner) or re.fullmatch(r"\s*[,·ㆍ/]\s*", gap)
        is_sido = name not in places and (name in SIDO_LABELS or name.removesuffix("시") in SIDO_LABELS)
        if (is_sido and (listed or gap.isspace())) or (listed and name in places):
            short |= forms - WORD_NAMES
        for w in forms:
            if w in ("광주", "광주시") and gap.isspace() and before in ("경기", "경기도"):
                continue
            sido.update(REGION_WORDS.get(w) or ([] if w in places else REGION_WORDS.get(w.removesuffix("시"), [])))
        before, end = token, m.end()
    found = []
    for label, last in lasts:
        if label in SIDO_LABELS:
            named = SIDO_LABELS[label] in sido
        else:
            named = last in places and (last in words or (last.endswith(("시", "군")) and last[:-1] in short))
        if named:
            found.append(label)
    return found


def _with_matches(labels: list[str], max_labels: int, question: str) -> tuple[list[str], str]:
    """A long label list for a question card: both ends as without a question, the labels the question names in
    between ("…" where labels are left out); and a note with the count when more than CARD_MATCHES match."""
    head, tail = max_labels - 3, len(labels) - 3
    hits = [i for i in question_labels(labels, question) if head <= i < tail]
    shown, last = labels[:head], head - 1
    for i in [*sorted(hits[:CARD_MATCHES]), tail]:
        shown += (["…"] if i > last + 1 else []) + ([labels[i]] if i < tail else [])
        last = i
    left = len(hits) - CARD_MATCHES
    return shown + labels[tail:], (f" (질문과 겹치는 값 {left}개 더 있음)" if left > 0 else "")


def card_text(record: TableRecord | dict[str, Any], max_items: int = CARD_ITEMS, max_labels: int = CARD_LABELS,
              question: str | None = None) -> str:
    """One table -> the short card the stage 2 selector reads (T2-48, prompt v5m). Not a search text: no model was
    trained on it, so it may change with the prompt that reads it.

    Lines: the name as the table gives it (the region tail and brackets tell siblings apart), survey / cycle / period,
    the items (first max_items, the count when there are more), then every category with its label count and first
    max_labels labels (a longer list keeps its first and last ones); a region category shows which levels it covers instead of place names.

    question (T3-81, prompt v6m; None = the card above, as before): a long list also shows the labels that share
    letters with the question (at most CARD_MATCHES, the count of the rest), and a region category names the regions
    of the question it holds (at most CARD_REGIONS).
    """
    if not isinstance(record, TableRecord):
        record = TableRecord.model_validate(record)
    rec = record.model_dump()
    info = rec["info"]
    cycle = "·".join(CYCLE.get(c, c) for c in rec.get("cycle", []))
    head = f"조사: {info['survey_name']}"
    if cycle:
        head += f" | 주기: {cycle}"
    if rec.get("start") is not None:
        head += " | 수록기간: " + (str(rec["start"]) if rec["start"] == rec["end"] else f"{rec['start']}~{rec['end']}")
    lines = [f"통계표: {_unify(info['table_name'])}", head]
    items = list(dict.fromkeys(i for i in map(norm_item, rec.get("items", [])) if i))
    if items:
        more = f" 외 {len(items) - max_items}개" if len(items) > max_items else ""
        lines.append(f"항목({len(items)}개): " + ", ".join(items[:max_items]) + more)
    for c in rec.get("classes", []):
        labels = list(dict.fromkeys(norm_label(x) for x in c["labels"] if x.strip()))
        name = _unify(c["name"])
        if c.get("levels"):
            line = f"분류 {name}: 지역 단위 {region_summary(c['levels'])}"
            if question and (regions := question_regions(labels, question)):
                more = f" 외 {len(regions) - CARD_REGIONS}개" if len(regions) > CARD_REGIONS else ""
                line += " | 질문 지역: " + ", ".join(regions[:CARD_REGIONS]) + more
            lines.append(line)
        elif question and len(labels) > max_labels:
            shown, note = _with_matches(labels, max_labels, question)
            lines.append(f"분류 {name}({len(labels)}개): " + ", ".join(shown) + note)
        else:
            # a long list keeps both ends: an ordered category (ages, sizes) shows where it starts and stops
            shown = labels if len(labels) <= max_labels else labels[: max_labels - 3] + ["…"] + labels[-3:]
            lines.append(f"분류 {name}({len(labels)}개): " + ", ".join(shown))
    return "\n".join(lines)


def text_format(spec: IndexSpec, dense: Any) -> str:
    """The table text the whole search uses: the dense collection's format; spec.text_format, when set, must agree
    (T2-41 S4: from pipeline.text_format, which took the old settings object).

    In: spec = the index spec (text_format = TEXT_FORMAT or None); dense = the dense list (its doc_format, if any).
    Out: the format name used for BM25, the re-ranker passages and stage 2 passages.
    Side effects: raises ValueError when spec.text_format disagrees with the collection.
    Node: none directly (load_resources calls it once).
    """
    built = getattr(dense, "doc_format", None)
    fmt = built if built in FORMATS else (spec.text_format or DOC_FORMAT)  # KURE collections: our default
    if spec.text_format and spec.text_format != fmt:
        raise ValueError(f"TEXT_FORMAT={spec.text_format} but the collection holds {fmt!r} text")
    return fmt

