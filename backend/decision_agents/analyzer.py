"""
法律分析智能体 - 使用LLM进行法律分析和处罚建议
"""
from __future__ import annotations

import os
import json
from typing import Any, Dict
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class LegalAnalyzer:
    """法律分析智能体 - 基于证据进行法律分析"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.2,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是资深的市场监管法律专家，擅长反垄断、反不正当竞争等领域。

请根据案件信息和检索到的法规、案例，进行专业的法律分析：

1. **法律依据识别**：列出适用的法律条文，说明违法行为与法条的匹配关系

2. **违法构成分析**：分析是否构成违法，违法情节严重程度

3. **处罚幅度建议**：
   - 根据法律规定提出罚款幅度
   - 如果有销售额，计算具体罚款金额范围
   - 参考类案裁量

4. **风险提示**：指出需要注意的程序要点和证据要求

请用中文输出，结构清晰，分点说明。"""),
            ("human", """案件信息：
案件类型：{case_type}
违法主体：{subject}
违法行为：{behavior}
销售额：{sales}

法规依据：
{laws}

参考案例：
{cases}

请进行法律分析。"""),
        ])

    def analyze(self, case_info: Dict[str, Any], laws: list, cases: list) -> Dict[str, Any]:
        """进行法律分析"""
        try:
            case_type = case_info.get("case_type", "")
            subject = case_info.get("subject", "")
            behavior = case_info.get("behavior", "")
            sales = case_info.get("annual_sales", "")
            
            laws_str = "\n".join([f"{i+1}. {law.get('title', '')}: {law.get('content', '')[:200]}..." for i, law in enumerate(laws)]) or "暂无"
            cases_str = "\n".join([f"{i+1}. {case.get('title', '')}: {case.get('content', '')[:200]}..." for i, case in enumerate(cases)]) or "暂无"

            result = self.llm.invoke(self.prompt.format(
                case_type=case_type,
                subject=subject,
                behavior=behavior,
                sales=sales,
                laws=laws_str,
                cases=cases_str
            ))

            return {
                "analysis": result.content,
                "legal_basis": [law.get("title", "") for law in laws],
                "cases": [case.get("title", "") for case in cases],
                "has_laws": len(laws) > 0,
                "has_cases": len(cases) > 0,
            }
        except Exception as e:
            print(f"LegalAnalyzer分析失败: {e}")
            return {"analysis": "分析失败，请稍后重试", "legal_basis": [], "cases": []}
