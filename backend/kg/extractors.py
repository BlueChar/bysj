from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover
    ChatOpenAI = None


load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL", "Qwen/Qwen3-8B")
BASE_URL = os.getenv("BASE_URL", "https://api.siliconflow.cn/v1")
KG_ENABLE_LLM = os.getenv("KG_ENABLE_LLM", "true").lower() == "true"


LAW_CONCEPT_KEYWORDS = {
    "行政处罚": ["行政处罚", "处罚"],
    "罚款": ["罚款"],
    "没收": ["没收", "违法所得"],
    "听证": ["听证"],
    "调查程序": ["调查", "立案", "检查"],
    "复议诉讼": ["复议", "诉讼"],
    "从轻处罚": ["从轻", "减轻"],
    "从重处罚": ["从重", "加重"],
}

CASE_CONCEPT_KEYWORDS = {
    "广告违法": ["广告", "虚假宣传"],
    "价格违法": ["价格", "欺诈"],
    "反垄断": ["垄断", "经营者集中"],
    "食品安全": ["食品", "食品安全"],
    "网络交易": ["网络", "平台", "电子商务"],
}

PENALTY_KEYWORDS = {
    "罚款": ["罚款"],
    "没收违法所得": ["没收违法所得", "没收非法所得"],
    "没收非法财物": ["没收非法财物", "没收"],
    "责令改正": ["责令改正", "限期改正"],
}

PROCEDURE_KEYWORDS = {
    "调查程序": ["调查", "检查", "询问"],
    "听证程序": ["听证"],
    "救济程序": ["复议", "诉讼"],
}


class LawSemanticExtraction(BaseModel):
    legal_concepts: list[str] = Field(default_factory=list)
    penalty_types: list[str] = Field(default_factory=list)
    procedure_concepts: list[str] = Field(default_factory=list)
    summary: str = ""


class CaseSemanticExtraction(BaseModel):
    violation_concepts: list[str] = Field(default_factory=list)
    summary: str = ""


def _pick_keywords(text: str, mapping: dict[str, list[str]]) -> list[str]:
    results: list[str] = []
    for label, keywords in mapping.items():
        if any(keyword in text for keyword in keywords):
            results.append(label)
    return results


class _BaseExtractor:
    def __init__(self) -> None:
        self._model = None

    def _get_model(self):
        if not KG_ENABLE_LLM or not API_KEY or ChatOpenAI is None:
            return None
        if self._model is None:
            self._model = ChatOpenAI(
                model=MODEL,
                openai_api_key=API_KEY,
                openai_api_base=BASE_URL,
                temperature=0,
                timeout=60,
            )
        return self._model


class LawSemanticExtractor(_BaseExtractor):
    def extract(self, law_title: str, article_label: str, article_text: str, use_llm: bool = True) -> LawSemanticExtraction:
        heuristic = LawSemanticExtraction(
            legal_concepts=_pick_keywords(article_text, LAW_CONCEPT_KEYWORDS),
            penalty_types=_pick_keywords(article_text, PENALTY_KEYWORDS),
            procedure_concepts=_pick_keywords(article_text, PROCEDURE_KEYWORDS),
            summary=(article_text or "")[:180],
        )

        if not use_llm:
            return heuristic

        model = self._get_model()
        if model is None:
            return heuristic

        prompt = (
            "你是一个法律法规分析专家。请从以下法律条文中提取关键信息，用于构建知识图谱。\n\n"
            "请提取：\n"
            "1. 法律概念（如：行政处罚、罚款、听证程序、从轻处罚等）\n"
            "2. 处罚类型（如：罚款、没收违法所得、责令改正等）\n"
            "3. 程序概念（如：调查程序、听证程序、救济程序等）\n\n"
            f"法规名称：{law_title}\n"
            f"条款编号：{article_label}\n"
            f"条款内容：\n{article_text[:1500]}"
        )
        try:
            result = model.with_structured_output(LawSemanticExtraction).invoke(prompt)
            return self._merge_law(heuristic, result)
        except Exception:
            return heuristic

    @staticmethod
    def _merge_law(base: LawSemanticExtraction, extra: LawSemanticExtraction) -> LawSemanticExtraction:
        return LawSemanticExtraction(
            legal_concepts=sorted(set(base.legal_concepts + extra.legal_concepts)),
            penalty_types=sorted(set(base.penalty_types + extra.penalty_types)),
            procedure_concepts=sorted(set(base.procedure_concepts + extra.procedure_concepts)),
            summary=extra.summary or base.summary,
        )


class CaseSemanticExtractor(_BaseExtractor):
    def extract(self, case_title: str, case_text: str, use_llm: bool = True) -> CaseSemanticExtraction:
        heuristic = CaseSemanticExtraction(
            violation_concepts=_pick_keywords(case_text, CASE_CONCEPT_KEYWORDS),
            summary=(case_text or "")[:220],
        )

        if not use_llm:
            return heuristic

        model = self._get_model()
        if model is None:
            return heuristic

        prompt = (
            "你是一个法律案件分析专家。请从以下行政处罚决定书中提取关键信息，用于构建知识图谱。\n\n"
            "请提取：\n"
            "1. 违法行为类型（如：垄断、不正当竞争、价格违法、广告违法等）\n"
            "2. 涉事行业（如：保险、电力、供水、建材、汽车等）\n"
            "3. 处罚类型（如：罚款、没收违法所得、责令改正等）\n"
            "4. 简要摘要（100字以内）\n\n"
            f"案件标题：{case_title}\n"
            f"案件内容：\n{case_text[:2000]}"
        )
        try:
            result = model.with_structured_output(CaseSemanticExtraction).invoke(prompt)
            return self._merge_case(heuristic, result)
        except Exception:
            return heuristic

    @staticmethod
    def _merge_case(base: CaseSemanticExtraction, extra: CaseSemanticExtraction) -> CaseSemanticExtraction:
        return CaseSemanticExtraction(
            violation_concepts=sorted(set(base.violation_concepts + extra.violation_concepts)),
            summary=extra.summary or base.summary,
        )


def summarize_properties(properties: dict[str, Any]) -> str:
    for key in ("summary", "text", "fact_excerpt", "source_excerpt", "content"):
        value = properties.get(key)
        if value:
            return str(value)[:220]
    return ""

