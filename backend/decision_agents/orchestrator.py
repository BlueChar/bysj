
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field


class CaseInfo(BaseModel):
    case_type: str = Field(description="案件类型")
    subject: str = Field(description="违法主体")
    behavior: str = Field(description="违法行为")
    industry: str = Field(default="", description="所属行业")
    location: str = Field(default="", description="发生地点")
    annual_sales: str = Field(default="", description="上一年度销售额")
    harm_consequences: str = Field(default="", description="危害后果")


class SessionState:
    """会话状态 - 保存对话历史和案件信息"""
    
    def __init__(self):
        self.messages = []
        self.case_info = CaseInfo(case_type="", subject="", behavior="")
        self.analysis_result = ""
        self.retrieved_docs = []
    
    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
    
    def get_context(self) -> str:
        """获取对话上下文"""
        context = []
        for msg in self.messages[-5:]:  # 最近5条消息
            context.append(f"{msg['role']}: {msg['content']}")
        return "\n".join(context)


class IntakeAgent:
    """信息提取智能体"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.3,
            base_url=os.getenv("BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
        self.parser = PydanticOutputParser(pydantic_object=CaseInfo)
    
    def extract(self, user_input: str, context: str = "") -> CaseInfo:
        """提取案件信息，支持上下文"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是专业的法律案件信息提取专家。

已知上下文：
{context}

请分析用户最新输入，提取或更新案件信息。
如果信息不完整，对应字段可以留空。
如果用户只是打招呼或闲聊，case_type填"chat"。

请按照JSON格式输出。"""),
            ("human", "用户输入：{input}\n\n{format_instructions}"),
        ])
        
        chain = prompt | self.llm | self.parser
        return chain.invoke({
            "input": user_input,
            "context": context,
            "format_instructions": self.parser.get_format_instructions()
        })
    
    def check_info(self, case_info: CaseInfo) -> tuple[bool, list[str]]:
        """检查信息是否足够"""
        missing = []
        if not case_info.case_type or case_info.case_type == "chat":
            missing.append("案件类型")
        if not case_info.subject:
            missing.append("违法主体")
        if not case_info.behavior:
            missing.append("违法行为描述")
        return len(missing) == 0, missing


class QueryOptimizerAgent:
    """查询优化智能体"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.3,
            base_url=os.getenv("BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
    
    def optimize(self, case_info: CaseInfo) -> str:
        """生成优化的检索查询词"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是专业的法律检索专家，请根据案件信息生成最佳检索查询词。"),
            ("human", """案件类型：{case_type}
违法主体：{subject}
违法行为：{behavior}
行业：{industry}
地点：{location}

请生成一个完整的检索查询词，包含案件类型和违法行为关键词。"""),
        ])
        
        result = self.llm.invoke(prompt.format(
            case_type=case_info.case_type,
            subject=case_info.subject,
            behavior=case_info.behavior,
            industry=case_info.industry,
            location=case_info.location
        ))
        return result.content.strip()


class EvidenceRetriever:
    """证据检索智能体"""
    
    def __init__(self):
        from ..rag_utils import retrieve_documents
        self.retrieve_documents = retrieve_documents
    
    def retrieve(self, query: str, top_k: int = 5) -> dict:
        """检索证据"""
        return self.retrieve_documents(query, top_k=top_k)


class LegalAnalyzerAgent:
    """法律分析智能体"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.2,
            base_url=os.getenv("BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
    
    def analyze(self, case_info: CaseInfo, laws: List[Dict], context: str = "") -> str:
        """进行法律分析"""
        laws_str = "\n".join([
            f"{i+1}. [{l.get('graph_type', 'law')}] {l.get('filename', '')}: {l.get('text', '')[:300]}..." 
            for i, l in enumerate(laws)
        ]) or "暂无相关法规"
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是资深的市场监管法律专家，请根据案件信息和检索到的法规进行专业分析。

分析结构：
1. 法律依据：列出适用的法律条文
2. 违法构成：分析是否构成违法
3. 处罚建议：根据法律规定提出处罚幅度
4. 风险提示：指出需要注意的要点

请用中文输出，结构清晰。"""),
            ("human", """对话上下文：
{context}

案件信息：
类型：{case_type}
主体：{subject}
行为：{behavior}
销售额：{sales}

法规依据：
{laws}

请进行法律分析。"""),
        ])
        
        result = self.llm.invoke(prompt.format(
            context=context,
            case_type=case_info.case_type,
            subject=case_info.subject,
            behavior=case_info.behavior,
            sales=case_info.annual_sales,
            laws=laws_str
        ))
        return result.content


class ResponseComposerAgent:
    """回复生成智能体"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.3,
            base_url=os.getenv("BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
    
    def compose(self, case_info: CaseInfo, analysis: str, context: str = "") -> str:
        """生成友好回复"""
        case_str = f"案件类型：{case_info.case_type}\n主体：{case_info.subject}\n行为：{case_info.behavior}"
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是友好的法律助手，请根据对话历史和法律分析结果生成自然友好的回复。

要求：
- 使用口语化表达，避免生硬术语
- 结构清晰，可以分点说明
- 适当引用法律条文
- 如果有追问，保持友好态度

请直接输出回复文本，不要JSON格式。"""),
            ("human", """对话历史：
{context}

案件信息：
{case_info}

法律分析：
{analysis}

请生成友好的回复。"""),
        ])
        
        result = self.llm.invoke(prompt.format(
            context=context,
            case_info=case_str,
            analysis=analysis
        ))
        return result.content


class ClarificationAgent:
    """追问澄清智能体"""
    
    def __init__(self):
        self.llm = ChatOpenAI(
            model=os.getenv("MODEL", "Qwen/Qwen3.5-4B"),
            temperature=0.4,
            base_url=os.getenv("BASE_URL", "https://api.siliconflow.cn/v1"),
            api_key=os.getenv("ARK_API_KEY", os.getenv("OPENAI_API_KEY", "dummy")),
        )
    
    def ask(self, missing_fields: list[str], context: str = "") -> str:
        """生成追问问题"""
        prompt = ChatPromptTemplate.from_messages([
            ("system", """你是友好的法律助手，当案件信息不完整时需要向用户追问。

请根据缺失的信息，友好地询问用户补充。

要求：
- 使用自然友好的语言
- 一次只问一个问题
- 保持对话流畅

请直接输出追问内容，不要JSON格式。"""),
            ("human", """对话历史：
{context}

缺失的信息：
{missing}

请生成追问。"""),
        ])
        
        result = self.llm.invoke(prompt.format(
            context=context,
            missing="\n".join(missing_fields)
        ))
        return result.content


class LegalDecisionOrchestrator:
    """真正的多智能体调度器 - 支持完整对话"""
    
    def __init__(self):
        self.intake_agent = IntakeAgent()
        self.query_optimizer = QueryOptimizerAgent()
        self.retriever = EvidenceRetriever()
        self.analyzer = LegalAnalyzerAgent()
        self.composer = ResponseComposerAgent()
        self.clarification_agent = ClarificationAgent()
        self.sessions: Dict[str, SessionState] = {}
    
    def _get_session(self, user_id: str, session_id: str) -> SessionState:
        """获取或创建会话"""
        key = f"{user_id}:{session_id}"
        if key not in self.sessions:
            self.sessions[key] = SessionState()
        return self.sessions[key]
    
    def process(self, user_id: str, session_id: str, user_input: str) -> Dict[str, Any]:
        """处理用户请求 - 支持多轮对话"""
        session = self._get_session(user_id, session_id)
        session.add_message("user", user_input)
        
        steps = []
        
        # Step 1: 信息提取
        steps.append({"icon": "📋", "label": "IntakeAgent", "detail": "提取案件信息"})
        context = session.get_context()
        case_info = self.intake_agent.extract(user_input, context)
        
        # 合并已有信息
        if session.case_info.case_type:
            case_info.case_type = case_info.case_type or session.case_info.case_type
            case_info.subject = case_info.subject or session.case_info.subject
            case_info.behavior = case_info.behavior or session.case_info.behavior
            case_info.annual_sales = case_info.annual_sales or session.case_info.annual_sales
        
        session.case_info = case_info
        
        # 如果是闲聊
        if case_info.case_type == "chat":
            response = "您好！我是法律案件分析助手，可以为您提供法律分析服务。请描述您遇到的案件情况。"
            session.add_message("assistant", response)
            return {
                "response": response,
                "rag_trace": {"rag_steps": steps}
            }
        
        # Step 2: 检查是否需要追问
        has_enough, missing = self.intake_agent.check_info(case_info)
        if not has_enough:
            steps.append({"icon": "❓", "label": "ClarificationAgent", "detail": f"追问缺失信息: {', '.join(missing)}"})
            response = self.clarification_agent.ask(missing[:1], context)  # 一次只问一个
            session.add_message("assistant", response)
            return {
                "response": response,
                "case_info": case_info.dict(),
                "pending_interaction": {"fields": missing},
                "rag_trace": {"rag_steps": steps}
            }
        
        # Step 3: 查询优化
        steps.append({"icon": "🔧", "label": "QueryOptimizer", "detail": "优化检索关键词"})
        query = self.query_optimizer.optimize(case_info)
        
        # Step 4: 证据检索
        steps.append({"icon": "🔍", "label": "EvidenceRetriever", "detail": f"检索证据"})
        result = self.retriever.retrieve(query, top_k=5)
        laws = result.get("docs", [])
        session.retrieved_docs = laws
        
        # Step 5: 法律分析
        steps.append({"icon": "⚖️", "label": "LegalAnalyzer", "detail": "进行法律分析"})
        analysis = self.analyzer.analyze(case_info, laws, context)
        session.analysis_result = analysis
        
        # Step 6: 回复生成
        steps.append({"icon": "💬", "label": "ResponseComposer", "detail": "生成友好回复"})
        response = self.composer.compose(case_info, analysis, context)
        session.add_message("assistant", response)
        
        return {
            "response": response,
            "case_info": case_info.dict(),
            "analysis": analysis,
            "evidence_items": laws,
            "rag_trace": {
                "tool_used": True,
                "rag_steps": steps,
                "retrieved_docs": [
                    {"filename": l.get("filename"), "text": l.get("text", "")[:200], "score": l.get("score", 0)} 
                    for l in laws
                ]
            }
        }
    
    async def process_stream(self, user_id: str, session_id: str, user_input: str):
        """流式处理"""
        result = self.process(user_id, session_id, user_input)
        
        for step in result["rag_trace"]["rag_steps"]:
            yield f"data: {json.dumps({'type': 'agent_step', 'agent': step['label'], 'data': step}, ensure_ascii=False)}\n\n"
        
        final_data = json.dumps({
            'type': 'final_answer',
            'content': result['response'],
            'data': result,
            'evidence_items': result.get('evidence_items', [])
        }, ensure_ascii=False)
        yield f"data: {final_data}\n\n"
        yield "data: [DONE]\n\n"
    
    def reset_session(self, user_id: str, session_id: str):
        """重置会话"""
        key = f"{user_id}:{session_id}"
        if key in self.sessions:
            del self.sessions[key]
    
    def get_run(self, user_id: str, run_id: str):
        """获取运行记录"""
        key = f"{user_id}:{run_id}"
        return self.sessions.get(key)
    
    def resume_run(self, user_id: str, run_id: str, data: Dict[str, Any]):
        """恢复运行"""
        message = data.get("message", "")
        return self.process(user_id, run_id, message)
