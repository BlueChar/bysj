from __future__ import annotations

from typing import Literal, Optional, TypedDict
import os
import ssl
import time

import httpx
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from .rag_utils import generate_hypothetical_document, retrieve_documents, step_back_expand
from .tools import emit_rag_step


load_dotenv()

API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL", "Qwen/Qwen3.5-4B")
BASE_URL = os.getenv("BASE_URL", "https://api.siliconflow.cn/v1")
GRADE_MODEL = os.getenv("GRADE_MODEL", MODEL)

_ssl_ctx = ssl.create_default_context()
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE
_http_client = httpx.Client(verify=_ssl_ctx)

if API_KEY:
    os.environ["OPENAI_API_KEY"] = API_KEY
if BASE_URL:
    os.environ["OPENAI_API_BASE"] = BASE_URL

_grader_model = None
_router_model = None


def _get_grader_model():
    global _grader_model
    if not API_KEY or not GRADE_MODEL:
        return None
    if _grader_model is None:
        _grader_model = ChatOpenAI(
            model=GRADE_MODEL,
            openai_api_key=API_KEY,
            openai_api_base=BASE_URL,
            temperature=0,
            timeout=60,
            http_client=_http_client,
        )
    return _grader_model


def _get_router_model():
    global _router_model
    if not API_KEY or not MODEL:
        return None
    if _router_model is None:
        _router_model = ChatOpenAI(
            model=MODEL,
            openai_api_key=API_KEY,
            openai_api_base=BASE_URL,
            temperature=0,
            timeout=60,
            http_client=_http_client,
        )
    return _router_model


class RewriteStrategy(BaseModel):
    strategy: Literal["step_back", "hyde", "complex"]


class RAGState(TypedDict):
    question: str
    query: str
    context: str
    docs: list[dict]
    route: Optional[str]
    user_id: str
    expansion_type: Optional[str]
    expanded_query: Optional[str]
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]
    rag_trace: Optional[dict]


def _format_docs(docs: list[dict]) -> str:
    blocks = []
    for index, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        blocks.append(f"[{index}] {source} ({page})\n{doc.get('text', '')}")
    return "\n\n---\n\n".join(blocks)


def _graph_step(meta: dict) -> None:
    if meta.get("graph_enabled") is False:
        emit_rag_step("KG", "Graph retrieval skipped", meta.get("graph_error", "Neo4j unavailable"))
        return
    if meta.get("graph_applied"):
        detail = ", ".join(meta.get("graph_relation_paths") or [])
        emit_rag_step("KG", f"Graph hits: {meta.get('graph_hits', 0)}", detail)


def retrieve_initial(state: RAGState) -> RAGState:
    query = state["question"]
    user_id = state.get("user_id", "")
    emit_rag_step("R", "Retrieving knowledge base", f"query: {query[:80]}")
    retrieved = retrieve_documents(query, top_k=5, user_id=user_id)
    docs = retrieved.get("docs", [])
    meta = retrieved.get("meta", {})
    _graph_step(meta)
    emit_rag_step(
        "V",
        "Vector retrieval finished",
        f"mode: {meta.get('retrieval_mode', 'hybrid')}, hits: {len(docs)}",
    )
    context = _format_docs(docs)
    rag_trace = {
        "tool_used": True,
        "tool_name": "search_knowledge_base",
        "query": query,
        "expanded_query": query,
        "retrieved_chunks": docs,
        "initial_retrieved_chunks": docs,
        "retrieval_stage": "initial",
        "rerank_enabled": meta.get("rerank_enabled"),
        "rerank_applied": meta.get("rerank_applied"),
        "rerank_model": meta.get("rerank_model"),
        "rerank_endpoint": meta.get("rerank_endpoint"),
        "rerank_error": meta.get("rerank_error"),
        "retrieval_mode": meta.get("retrieval_mode"),
        "candidate_k": meta.get("candidate_k"),
        "leaf_retrieve_level": meta.get("leaf_retrieve_level"),
        "auto_merge_enabled": meta.get("auto_merge_enabled"),
        "auto_merge_applied": meta.get("auto_merge_applied"),
        "auto_merge_threshold": meta.get("auto_merge_threshold"),
        "auto_merge_replaced_chunks": meta.get("auto_merge_replaced_chunks"),
        "auto_merge_steps": meta.get("auto_merge_steps"),
        "graph_enabled": meta.get("graph_enabled"),
        "graph_applied": meta.get("graph_applied"),
        "graph_hits": meta.get("graph_hits"),
        "graph_query": meta.get("graph_query"),
        "graph_relation_paths": meta.get("graph_relation_paths"),
    }
    return {"query": query, "docs": docs, "context": context, "rag_trace": rag_trace}


def grade_documents_node(state: RAGState) -> RAGState:
    docs = state.get("docs", [])
    if docs:
        emit_rag_step("G", "Documents available", f"using {len(docs)} chunks directly")
        rag_trace = state.get("rag_trace", {}) or {}
        rag_trace.update({"grade_score": "auto", "grade_route": "generate_answer", "rewrite_needed": False})
        return {"route": "generate_answer", "rag_trace": rag_trace}

    emit_rag_step("G", "No documents found", "rewriting query")
    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update({"grade_score": "no", "grade_route": "rewrite_question", "rewrite_needed": True})
    return {"route": "rewrite_question", "rag_trace": rag_trace}


def rewrite_question_node(state: RAGState) -> RAGState:
    question = state["question"]
    emit_rag_step("Q", "Rewriting query")
    router = _get_router_model()
    strategy = "step_back"
    if router is not None:
        prompt = (
            "Choose the best retrieval expansion strategy: step_back, hyde, or complex.\n"
            f"Question: {question}"
        )
        try:
            decision = router.with_structured_output(RewriteStrategy).invoke(
                [{"role": "user", "content": prompt}]
            )
            strategy = decision.strategy
        except Exception:
            strategy = "step_back"

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    if strategy in {"step_back", "complex"}:
        step_back = step_back_expand(question)
        step_back_question = step_back.get("step_back_question", "")
        step_back_answer = step_back.get("step_back_answer", "")
        expanded_query = step_back.get("expanded_query", question)

    if strategy in {"hyde", "complex"}:
        hypothetical_doc = generate_hypothetical_document(question)

    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update(
        {
            "rewrite_strategy": strategy,
            "rewrite_query": expanded_query,
            "step_back_question": step_back_question,
            "step_back_answer": step_back_answer,
            "hypothetical_doc": hypothetical_doc,
        }
    )
    return {
        "expansion_type": strategy,
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
        "rag_trace": rag_trace,
    }


def retrieve_expanded(state: RAGState) -> RAGState:
    strategy = state.get("expansion_type") or "step_back"
    emit_rag_step("R2", "Retrieving with expanded query", strategy)
    docs: list[dict] = []
    meta: dict = {}

    user_id = state.get("user_id", "")
    
    if strategy in {"hyde", "complex"}:
        hypothetical_doc = state.get("hypothetical_doc") or generate_hypothetical_document(state["question"])
        result = retrieve_documents(hypothetical_doc, top_k=5, user_id=user_id)
        docs.extend(result.get("docs", []))
        meta = result.get("meta", {})
        _graph_step(meta)

    if strategy in {"step_back", "complex"}:
        expanded_query = state.get("expanded_query") or state["question"]
        result = retrieve_documents(expanded_query, top_k=5, user_id=user_id)
        docs.extend(result.get("docs", []))
        meta = result.get("meta", {}) or meta
        _graph_step(meta)

    deduped: list[dict] = []
    seen = set()
    for item in docs:
        key = item.get("node_id") or item.get("chunk_id") or (
            item.get("filename"),
            item.get("page_number"),
            item.get("text"),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    for index, item in enumerate(deduped, 1):
        item["rrf_rank"] = index

    context = _format_docs(deduped)
    rag_trace = state.get("rag_trace", {}) or {}
    rag_trace.update(
        {
            "expanded_query": state.get("expanded_query") or state["question"],
            "expansion_type": strategy,
            "retrieved_chunks": deduped,
            "expanded_retrieved_chunks": deduped,
            "retrieval_stage": "expanded",
            "rerank_enabled": meta.get("rerank_enabled"),
            "rerank_applied": meta.get("rerank_applied"),
            "rerank_model": meta.get("rerank_model"),
            "rerank_endpoint": meta.get("rerank_endpoint"),
            "rerank_error": meta.get("rerank_error"),
            "retrieval_mode": meta.get("retrieval_mode"),
            "candidate_k": meta.get("candidate_k"),
            "leaf_retrieve_level": meta.get("leaf_retrieve_level"),
            "auto_merge_enabled": meta.get("auto_merge_enabled"),
            "auto_merge_applied": meta.get("auto_merge_applied"),
            "auto_merge_threshold": meta.get("auto_merge_threshold"),
            "auto_merge_replaced_chunks": meta.get("auto_merge_replaced_chunks"),
            "auto_merge_steps": meta.get("auto_merge_steps"),
            "graph_enabled": meta.get("graph_enabled"),
            "graph_applied": meta.get("graph_applied"),
            "graph_hits": meta.get("graph_hits"),
            "graph_query": meta.get("graph_query"),
            "graph_relation_paths": meta.get("graph_relation_paths"),
        }
    )
    return {"docs": deduped, "context": context, "rag_trace": rag_trace}


def build_rag_graph():
    graph = StateGraph(RAGState)
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    graph.set_entry_point("retrieve_initial")
    graph.add_edge("retrieve_initial", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route"),
        {"generate_answer": END, "rewrite_question": "rewrite_question"},
    )
    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)
    return graph.compile()


rag_graph = build_rag_graph()


def run_rag_graph(question: str, user_id: str = "") -> dict:
    start_time = time.time()
    result = rag_graph.invoke(
        {
            "question": question,
            "query": question,
            "context": "",
            "docs": [],
            "route": None,
            "expansion_type": None,
            "expanded_query": None,
            "step_back_question": None,
            "step_back_answer": None,
            "hypothetical_doc": None,
            "rag_trace": None,
            "user_id": user_id,
        }
    )
    rag_trace = result.get("rag_trace", {}) or {}
    rag_trace["execution_time"] = time.time() - start_time
    return {
        "docs": result.get("docs", []),
        "context": result.get("context", ""),
        "rag_trace": rag_trace,
    }

