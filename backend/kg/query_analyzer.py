from __future__ import annotations

import os
import re
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import PydanticOutputParser
except ImportError:
    ChatOpenAI = None
    ChatPromptTemplate = None
    PydanticOutputParser = None


load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL", "Qwen/Qwen3.5-4B")
BASE_URL = os.getenv("BASE_URL", "https://api.siliconflow.cn/v1")


class QueryEntity(BaseModel):
    name: str = Field(description="实体名称")
    type: str = Field(description="实体类型: Law(法规), LawArticle(法条), Case(案例), LegalConcept(法律概念), Party(当事人), Authority(执法机关)")
    confidence: float = Field(description="置信度 0-1")
    synonyms: list[str] = Field(default_factory=list, description="同义词列表")


class QueryRelation(BaseModel):
    source: str = Field(description="源实体名称")
    relation_type: str = Field(description="关系类型: CITES_ARTICLE(引用法条), INVOLVES_CONCEPT(涉及概念), DECIDED_BY(由...裁决), INVOLVES_PARTY(涉及当事人)")
    target: str = Field(description="目标实体名称")


class QueryAnalysis(BaseModel):
    entities: list[QueryEntity] = Field(description="抽取的实体列表")
    relations: list[QueryRelation] = Field(description="抽取的关系列表")
    intent: str = Field(description="用户查询意图: law_retrieval(法规检索), case_retrieval(案例检索), legal_analysis(法律分析), penalty_calculation(处罚计算)")
    keywords: list[str] = Field(description="关键词列表")
    expanded_keywords: list[str] = Field(default_factory=list, description="扩展关键词")


CONCEPT_SYNONYMS = {
    "垄断协议": ["垄断协议", "固定价格", "划分市场", "联合抵制", "限制竞争", "价格垄断", "统一价格", "自律公约", "行业自律"],
    "滥用市场支配地位": ["滥用市场支配地位", "高定价", "不公平高价", "拒绝交易", "限定交易", "差别待遇"],
    "商业贿赂": ["商业贿赂", "回扣", "贿赂", "礼品", "不正当利益"],
    "虚假宣传": ["虚假宣传", "虚假广告", "虚假信息", "夸大宣传", "引人误解"],
    "价格欺诈": ["价格欺诈", "标价欺诈", "价格虚假", "价格陷阱"],
    "商标侵权": ["商标侵权", "假冒商标", "商标仿冒", "侵犯商标权"],
    "不正当竞争": ["不正当竞争", "反不正当竞争", "不正当竞争行为"],
    "行政处罚": ["行政处罚", "处罚", "罚款", "处罚决定"],
    "罚款": ["罚款", "罚款金额", "罚款数额", "罚金"],
    "听证": ["听证", "听证会", "听证程序"],
    "砖瓦": ["砖瓦", "建材", "砖", "瓦"],
    "协会": ["协会", "行业协会", "商会", "同业公会"],
}


LAW_ALIASES = {
    "反垄断法": ["中华人民共和国反垄断法", "反垄断法"],
    "反不正当竞争法": ["中华人民共和国反不正当竞争法", "反不正当竞争法"],
    "价格法": ["中华人民共和国价格法", "价格法"],
    "商标法": ["中华人民共和国商标法", "商标法"],
    "广告法": ["中华人民共和国广告法", "广告法"],
    "产品质量法": ["中华人民共和国产品质量法", "产品质量法"],
    "消费者权益保护法": ["中华人民共和国消费者权益保护法", "消费者权益保护法"],
    "食品安全法": ["中华人民共和国食品安全法", "食品安全法"],
    "行政处罚法": ["中华人民共和国行政处罚法", "行政处罚法"],
    "刑法": ["中华人民共和国刑法", "刑法"],
}


class QueryAnalyzer:
    def __init__(self):
        self._model = None
        self._parser = None
        self._prompt = None

    def _get_model(self):
        if not API_KEY or ChatOpenAI is None:
            return None
        if self._model is None:
            self._model = ChatOpenAI(
                model=MODEL,
                openai_api_key=API_KEY,
                openai_api_base=BASE_URL,
                temperature=0.1,
                timeout=60,
            )
            self._parser = PydanticOutputParser(pydantic_object=QueryAnalysis)
            self._prompt = ChatPromptTemplate.from_messages([
                ("system", """你是专业的法律查询分析专家。

请分析用户查询并提取以下信息：

1. **实体列表**（entities）：识别查询中的法律实体
   - Law（法规）：如《博物馆条例》、《中华人民共和国反垄断法》
   - LawArticle（法条）：如"第三条"、"第3条"
   - LegalConcept（法律概念）：如"垄断协议"、"虚假宣传"
   - Case（案例）：如涉及"处罚决定"的内容
   - Party（当事人）：如"某公司"、"某协会"
   - Authority（执法机关）：如"市场监督管理局"

2. **查询意图**（intent）：判断用户意图
   - law_retrieval：查询法规条文内容
   - case_retrieval：检索类似案例
   - legal_analysis：进行法律分析
   - penalty_calculation：计算处罚金额

3. **关键词**（keywords）：提取核心关键词，保持词语完整性
4. **扩展关键词**（expanded_keywords）：基于法律概念添加同义词

注意：关键词提取要保持词语完整性，例如"博物馆条例第三条"应作为完整短语处理，不要拆分为"博物馆条"、"例第三条"。

请严格按照JSON格式输出。"""),
                ("human", "用户查询：{query}\n\n{format_instructions}"),
            ])
        return self._model

    def _extract_entities_heuristically(self, query: str) -> list[QueryEntity]:
        entities = []
        
        for short_name, full_names in LAW_ALIASES.items():
            if short_name in query or any(name in query for name in full_names):
                entities.append(QueryEntity(
                    name=full_names[0],
                    type="Law",
                    confidence=0.95,
                    synonyms=full_names
                ))
        
        article_pattern = r"第([一二三四五六七八九十百零两0-9]+)条"
        for match in re.findall(article_pattern, query):
            entities.append(QueryEntity(
                name=f"第{match}条",
                type="LawArticle",
                confidence=0.9,
                synonyms=[f"第{match}条"]
            ))
        
        for concept, synonyms in CONCEPT_SYNONYMS.items():
            if any(syn in query for syn in synonyms):
                entities.append(QueryEntity(
                    name=concept,
                    type="LegalConcept",
                    confidence=0.85,
                    synonyms=synonyms
                ))
        
        case_keywords = ["案例", "判例", "处罚决定", "案件"]
        if any(keyword in query for keyword in case_keywords):
            entities.append(QueryEntity(
                name="案例",
                type="Case",
                confidence=0.8,
                synonyms=case_keywords
            ))
        
        authority_keywords = ["市场监督管理局", "市监局", "工商局", "物价局", "监管局"]
        for keyword in authority_keywords:
            if keyword in query:
                entities.append(QueryEntity(
                    name=keyword,
                    type="Authority",
                    confidence=0.7,
                    synonyms=[keyword]
                ))
        
        return entities

    def _determine_intent(self, query: str, entities: list[QueryEntity]) -> str:
        law_entities = [e for e in entities if e.type == "Law"]
        article_entities = [e for e in entities if e.type == "LawArticle"]
        
        if law_entities or article_entities:
            if "内容" in query or "条款" in query or "规定" in query:
                return "law_retrieval"
        
        case_entities = [e for e in entities if e.type == "Case"]
        if case_entities or "案例" in query or "判例" in query:
            return "case_retrieval"
        
        if "分析" in query or "如何" in query or "是否" in query:
            return "legal_analysis"
        
        if "处罚" in query or "罚款" in query or "金额" in query:
            return "penalty_calculation"
        
        return "law_retrieval"

    def analyze(self, query: str) -> QueryAnalysis:
        model = self._get_model()
        
        if model and self._prompt and self._parser:
            try:
                chain = self._prompt | model | self._parser
                result = chain.invoke({
                    "query": query,
                    "format_instructions": self._parser.get_format_instructions()
                })
                print(f"✅ LLM分析成功: 实体={len(result.entities)}个, 关键词={len(result.keywords)}个")
                return result
            except Exception as e:
                print(f"❌ LLM分析失败: {e}, 使用启发式回退")
        
        return self._fallback_analyze(query)

    def _fallback_analyze(self, query: str) -> QueryAnalysis:
        """启发式回退分析"""
        entities = self._extract_entities_heuristically(query)
        keywords = [e.name for e in entities]
        
        additional_keywords = re.findall(r"[\u4e00-\u9fff]{2,12}", query)
        for kw in additional_keywords:
            if kw not in keywords:
                keywords.append(kw)
        
        expanded_keywords = set(keywords)
        for concept, synonyms in CONCEPT_SYNONYMS.items():
            if any(kw in query for kw in synonyms):
                expanded_keywords.update(synonyms)
        
        intent = self._determine_intent(query, entities)
        
        return QueryAnalysis(
            entities=entities,
            relations=[],
            intent=intent,
            keywords=keywords[:10],
            expanded_keywords=list(expanded_keywords)[:20]
        )


_query_analyzer = QueryAnalyzer()


def analyze_query(query: str) -> QueryAnalysis:
    return _query_analyzer.analyze(query)