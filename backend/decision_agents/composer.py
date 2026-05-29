"""
响应生成智能体 - 使用LLM生成友好的回复
"""
from __future__ import annotations

import os
from typing import Any, Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


class ResponseComposer:
    """响应生成智能体 - 融合案件信息、法规、案例生成友好回复"""

    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.3,
            base_url=os.getenv("OPENAI_API_BASE", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一位友善的法律助手，擅长用通俗易懂的语言向用户解释法律分析结果。

你需要根据以下信息，生成一份专业但易懂的回复：
- 用户的案件情况
- 检索到的相关法规条文
- 参考的类似案例
- 专业的法律分析结果

要求：
1. 使用中文口语化表达，避免生硬的法律术语
2. 结构清晰，可以分点说明
3. 处罚建议要明确具体，引用相关法规依据
4. 如果有风险提示，要适当强调
5. 适当引用检索到的法规条文内容，让用户信服

输出格式：直接输出回复文本，不要JSON格式。"""),
            ("human", """## 案件信息
- 案件类型：{case_type}
- 违法主体：{subject}
- 违法行为：{behavior}

## 检索到的相关法规
{laws}

## 参考的类似案例
{cases}

## 专业分析结果
{analysis}

请生成一份综合了以上信息的友好回复。"""),
        ])

    def compose(self, case_info: Dict[str, Any], analysis: str, laws: List[Dict] = None, cases: List[Dict] = None) -> str:
        """生成最终回复"""
        try:
            case_type = case_info.get("case_type", "")
            subject = case_info.get("subject", "")
            behavior = case_info.get("behavior", "")

            # 格式化法规列表
            laws_str = ""
            if laws:
                for i, law in enumerate(laws[:5], 1):  # 最多5条
                    title = law.get("title", "未知法规")
                    content = law.get("content", "")[:300]  # 限制长度
                    laws_str += f"{i}. **{title}**\n{content}...\n\n"

            # 格式化案例列表
            cases_str = ""
            if cases:
                for i, case in enumerate(cases[:3], 1):  # 最多3条
                    title = case.get("title", "未知案例")
                    content = case.get("content", "")[:200]  # 限制长度
                    cases_str += f"{i}. **{title}**\n{content}...\n\n"

            # 如果没有检索到内容，使用默认值
            laws_str = laws_str or "暂无相关法规"
            cases_str = cases_str or "暂无类似案例"

            result = self.llm.invoke(self.prompt.format(
                case_type=case_type,
                subject=subject,
                behavior=behavior,
                laws=laws_str,
                cases=cases_str,
                analysis=analysis
            ))

            return result.content
        except Exception as e:
            print(f"ResponseComposer生成失败: {e}")
            return "抱歉，处理过程中出现问题，请稍后重试。"
