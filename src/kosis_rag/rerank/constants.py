"""Constants of the rerank stage (T2-41 S3; from rerank.py and hcx.py). RRF_C is kosis_rag.shared.constants.RRF_C."""

from __future__ import annotations

MODEL = "HCX-007"  # the stage 2 HCX selector's model
MAX_PICK = 5  # tables the HCX selector may pick
# thinking tokens count toward maxCompletionTokens (Phase 1 configs/model.yaml): leave room when thinking is on
MAX_TOKENS = {"none": 512, "low": 5120, "medium": 5120, "high": 8192}
# v2 (T2-09 dev): v1 asked for tables "that directly hold the number" and refused even rank-1 gold tables
# (lab/T2-09-hcx-no-answer/prompt_v1.txt); v2 asks for the measure only and leaves years and region detail to code.
# v3 clarifies the selector contract and examples while preserving v2's measure-only decision boundary.
PROMPT_VERSION = "v4"
PROMPT_FILE = f"stage2-hcx-{PROMPT_VERSION}.md"  # rerank/prompts/<file>: the HCX selector's system prompt
# T2-47: prompts a selector may run (SearchOptions.stage2_prompt). v4m = v4 byte for byte + section 5 and a
# "together" field: the 2-3 picked tables one question needs read together (multi-table answers in phase 1)
PROMPT_VERSIONS = ("v4", "v4m", "v5m", "v6m")
TOGETHER_PROMPTS = frozenset({"v4m", "v5m", "v6m"})  # prompts whose reply carries "together"
# T2-48: prompts that read the short table card (shared.tabletext.card_text) in place of the embedding passage. v5m
# also has the model write what it checked (indicators, conditions, fit) before "picked"; the parser reads only
# picked / reason / together, as before
CARD_PROMPTS = frozenset({"v5m", "v6m"})
# T3-81 (v6m): the model names the tables that count the measure ("fit") and, per condition, the tables that hold it
# ("has"); code counts the conditions and ranks (hcx.parse_counted)
COUNTED_PROMPTS = frozenset({"v6m"})
PICK_SLACK = 1  # counted prompts: a table stays picked while it holds at most this many conditions fewer than the best
# cards that also show the labels the question names, so they are made per question: text_of is (key, question) -> text
QUESTION_CARD_PROMPTS = frozenset({"v6m"})
# output cap of a request without thinking; a prompt not listed keeps the client's default (selectors.request_config)
PROMPT_MAX_TOKENS = {"v6m": 1024}
MAX_TOGETHER = 3  # tables phase 1 reads together at most (kosis_chat StatInput.tables, T1-30)
GPT_MODEL = "gpt-4o-mini"  # stage 2 "gpt": the same prompt and parser over OpenAI (T2-09 lab)
CLOVA_RERANK_MODEL = "reranker"  # stage 2 "clova": the CLOVA Studio reranker API has no model name; a label only
