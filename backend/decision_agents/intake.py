"""
法律案件信息提取智能体 - 使用LLM进行意图识别和信息提取
"""
from __future__ import annotations

import os
from typing import Any, Optional, Tuple
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class CaseInfo(BaseModel):
    """案件信息提取结果"""
    case_type: str = Field(description="案件类型，如：垄断协议、虚假宣传、价格违法等")
    subject: str = Field(description="违法主体名称")
    behavior: str = Field(description="违法行为描述")
    industry: Optional[str] = Field(description="所属行业")
    location: Optional[str] = Field(description="违法行为发生地")
    occurrence_time: Optional[str] = Field(description="违法行为发生时间")
    annual_sales: Optional[str] = Field(description="上一年度销售额")
    harm_consequences: Optional[str] = Field(description="危害后果")


class IntakeAgent:
    """信息提取智能体 - 识别案件类型和提取关键信息"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.3,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
        self.parser = PydanticOutputParser(pydantic_object=CaseInfo)
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是专业的法律案件信息提取专家。

用户输入可能是以下几种情况：
1. **案件咨询**：描述一个违法案件，请分析（如：某公司虚假宣传被处罚）
2. **法规查询**：询问某个法律条文（如：反垄断法第三条是什么）
3. **闲聊**：打招呼、问候等

判断规则：
- 如果用户询问具体法条、法规内容，case_type 填 "law_query"
- 如果用户描述违法事实或案件情况，case_type 填具体案件类型
- 如果用户只是打招呼或问候，case_type 填 "chat"

请分析用户输入，提取以下案件信息：
1. 案件类型（如垄断协议、虚假宣传、价格违法、商业贿赂、不正当竞争等）
2. 违法主体（单位名称或个人）
3. 违法行为描述（具体做了什么）
4. 所属行业（如建材、医药、互联网等）
5. 发生地点
6. 发生时间
7. 上一年度销售额（如有）
8. 危害后果

如果信息不完整，对应字段留空即可。

请按照JSON格式输出。"""),
            ("human", "{input}\n\n{format_instructions}"),
        ])

    def extract(self, user_input: str) -> CaseInfo:
        """提取案件信息"""
        try:
            chain = self.prompt | self.llm | self.parser
            result = chain.invoke({
                "input": user_input,
                "format_instructions": self.parser.get_format_instructions()
            })
            return result
        except Exception as e:
            print(f"IntakeAgent提取失败: {e}")
            return CaseInfo(case_type="chat", subject="", behavior=user_input)

    def has_enough_info(self, info: CaseInfo) -> Tuple[bool, list[str]]:
        """检查是否有足够信息"""
        missing = []
        if not info.case_type or info.case_type == "chat":
            missing.append("案件类型")
        if not info.subject:
            missing.append("违法主体")
        if not info.behavior:
            missing.append("违法行为描述")
        return (len(missing) == 0), missing
