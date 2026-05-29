from __future__ import annotations

from collections import defaultdict
from typing import Any
import json
import os
import ssl
import time

import httpx
import requests
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI

from .cache_manager import cache_manager
from .embedding import EmbeddingService
from .kg.retriever import GraphRetriever
from .milvus_client import MilvusManager
from .parent_chunk_store import ParentChunkStore


load_dotenv()

ARK_API_KEY = os.getenv("ARK_API_KEY")
MODEL = os.getenv("MODEL", "Qwen/Qwen3.5-4B")
BASE_URL = os.getenv("BASE_URL", "https://api.siliconflow.cn/v1")

if ARK_API_KEY:
    os.environ["OPENAI_API_KEY"] = ARK_API_KEY
if BASE_URL:
    os.environ["OPENAI_API_BASE"] = BASE_URL

RERANK_MODEL = os.getenv("RERANK_MODEL")
RERANK_BINDING_HOST = os.getenv("RERANK_BINDING_HOST")
RERANK_API_KEY = os.getenv("RERANK_API_KEY")
AUTO_MERGE_ENABLED = os.getenv("AUTO_MERGE_ENABLED", "true").lower() != "false"
AUTO_MERGE_THRESHOLD = int(os.getenv("AUTO_MERGE_THRESHOLD", "2"))
LEAF_RETRIEVE_LEVEL = int(os.getenv("LEAF_RETRIEVE_LEVEL", "3"))

_ssl_ctx = ssl.create_default_context()
_ssl_ctx.check_hostname = False
_ssl_ctx.verify_mode = ssl.CERT_NONE
_http_client = httpx.Client(verify=_ssl_ctx)

_global_embedding_service = EmbeddingService()
_global_milvus_manager = MilvusManager()
_global_parent_chunk_store = ParentChunkStore()
_global_graph_retriever = GraphRetriever()

_stepback_model = None


def _get_rerank_endpoint() -> str:
    if not RERANK_BINDING_HOST:
        return ""
    host = RERANK_BINDING_HOST.strip().rstrip("/")
    return host if host.endswith("/v1/rerank") else f"{host}/v1/rerank"


def _merge_to_parent_level(docs: list[dict], threshold: int = 2) -> tuple[list[dict], int]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups[parent_id].append(doc)

    merge_parent_ids = [parent_id for parent_id, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    parent_docs = _global_parent_chunk_store.get_documents_by_ids(merge_parent_ids)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

    merged_docs: list[dict] = []
    merged_count = 0
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if not parent_id or parent_id not in parent_map:
            merged_docs.append(doc)
            continue
        parent_doc = dict(parent_map[parent_id])
        score = doc.get("score")
        if score is not None:
            parent_doc["score"] = max(float(parent_doc.get("score", score)), float(score))
        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = len(groups[parent_id])
        merged_docs.append(parent_doc)
        merged_count += 1

    deduped: list[dict] = []
    seen = set()
    for item in merged_docs:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped, merged_count


def _auto_merge_documents(docs: list[dict], top_k: int) -> tuple[list[dict], dict[str, Any]]:
    if not AUTO_MERGE_ENABLED or not docs:
        return docs[:top_k], {
            "auto_merge_enabled": AUTO_MERGE_ENABLED,
            "auto_merge_applied": False,
            "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
            "auto_merge_replaced_chunks": 0,
            "auto_merge_steps": 0,
        }

    merged_docs, merged_count_l3_l2 = _merge_to_parent_level(docs, threshold=AUTO_MERGE_THRESHOLD)
    merged_docs, merged_count_l2_l1 = _merge_to_parent_level(merged_docs, threshold=AUTO_MERGE_THRESHOLD)
    merged_docs.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    merged_docs = merged_docs[:top_k]

    replaced_count = merged_count_l3_l2 + merged_count_l2_l1
    return merged_docs, {
        "auto_merge_enabled": AUTO_MERGE_ENABLED,
        "auto_merge_applied": replaced_count > 0,
        "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
        "auto_merge_replaced_chunks": replaced_count,
        "auto_merge_steps": int(merged_count_l3_l2 > 0) + int(merged_count_l2_l1 > 0),
    }


def _rerank_documents(query: str, docs: list[dict], top_k: int) -> tuple[list[dict], dict[str, Any]]:
    docs_with_rank = [{**doc, "rrf_rank": index} for index, doc in enumerate(docs, 1)]
    meta = {
        "rerank_enabled": bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST),
        "rerank_applied": False,
        "rerank_model": RERANK_MODEL,
        "rerank_endpoint": _get_rerank_endpoint(),
        "rerank_error": None,
        "candidate_count": len(docs_with_rank),
    }

    print(f"\n🔍 Rerank 处理开始")
    print(f"   配置: 启用={meta['rerank_enabled']}, 模型={meta['rerank_model']}")
    print(f"   输入: 文档数={len(docs)}, 目标top_k={top_k}")

    if not docs_with_rank or not meta["rerank_enabled"]:
        print(f"   ❌ Rerank 跳过: 文档数={len(docs_with_rank)}, 启用={meta['rerank_enabled']}")
        return docs_with_rank[:top_k], meta

    payload = {
        "model": RERANK_MODEL,
        "query": query,
        "documents": [doc.get("text", "") for doc in docs_with_rank],
        "top_n": min(top_k, len(docs_with_rank)),
        "return_documents": False,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {RERANK_API_KEY}",
    }
    try:
        meta["rerank_applied"] = True
        print(f"   🚀 调用 Rerank API: {meta['rerank_endpoint']}")
        print(f"   发送: 查询长度={len(query)}, 文档数={len(payload['documents'])}")
        
        response = requests.post(meta["rerank_endpoint"], headers=headers, json=payload, timeout=15)
        if response.status_code >= 400:
            meta["rerank_error"] = f"HTTP {response.status_code}: {response.text[:200]}"
            print(f"   ❌ API 错误: {meta['rerank_error']}")
            return docs_with_rank[:top_k], meta

        items = response.json().get("results", [])
        reranked = []
        for item in items:
            idx = item.get("index")
            if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
                doc = dict(docs_with_rank[idx])
                score = item.get("relevance_score")
                if score is not None:
                    doc["rerank_score"] = score
                reranked.append(doc)

        if reranked:
            print(f"   ✅ Rerank 成功: 输出文档数={len(reranked)}")
            if reranked:
                print(f"   最高分: {max([d.get('rerank_score', 0) for d in reranked]):.4f}")
                print(f"   最低分: {min([d.get('rerank_score', 0) for d in reranked]):.4f}")
            return reranked[:top_k], meta

        meta["rerank_error"] = "empty_rerank_results"
        print(f"   ❌ Rerank 结果为空")
        return docs_with_rank[:top_k], meta
    except (requests.RequestException, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        meta["rerank_error"] = str(exc)
        print(f"   ❌ 异常: {meta['rerank_error']}")
        return docs_with_rank[:top_k], meta


def _combine_vector_and_graph_docs(vector_docs: list[dict], graph_docs: list[dict], top_k: int) -> list[dict]:
    if not graph_docs:
        return vector_docs[:top_k]
    if not vector_docs:
        return graph_docs[:top_k]

    combined: list[dict] = []
    seen = set()
    vector_index = 0
    graph_index = 0

    while len(combined) < top_k and (vector_index < len(vector_docs) or graph_index < len(graph_docs)):
        if vector_index < len(vector_docs):
            item = vector_docs[vector_index]
            vector_index += 1
            key = item.get("node_id") or item.get("chunk_id") or (
                item.get("filename"),
                item.get("page_number"),
                item.get("text"),
            )
            if key not in seen:
                seen.add(key)
                combined.append(item)
            if len(combined) >= top_k:
                break

        if graph_index < len(graph_docs):
            item = graph_docs[graph_index]
            graph_index += 1
            key = item.get("node_id") or (
                item.get("filename"),
                item.get("page_number"),
                item.get("text"),
            )
            if key not in seen:
                seen.add(key)
                combined.append(item)

    return combined[:top_k]


def _get_stepback_model():
    global _stepback_model
    if not ARK_API_KEY or not MODEL:
        return None
    if _stepback_model is None:
        _stepback_model = ChatOpenAI(
            model=MODEL,
            openai_api_key=ARK_API_KEY,
            openai_api_base=BASE_URL,
            temperature=0.2,
            timeout=15,
            max_tokens=500,
            http_client=_http_client,
        )
    return _stepback_model


def get_llm():
    return _get_stepback_model()


def _invoke_text(prompt: str) -> str:
    model = _get_stepback_model()
    if not model:
        return ""
    try:
        return (model.invoke(prompt).content or "").strip()
    except Exception:
        return ""


def _generate_step_back_question(query: str) -> str:
    prompt = (
        "Rewrite the user's legal question as a more general step-back legal principle question. "
        "Return one sentence only.\n"
        f"Question: {query}"
    )
    return _invoke_text(prompt)


def _answer_step_back_question(step_back_question: str) -> str:
    if not step_back_question:
        return ""
    prompt = (
        "Answer the legal principle question briefly within 20 Chinese characters if possible. "
        "Return only the answer.\n"
        f"Question: {step_back_question}"
    )
    return _invoke_text(prompt)


def generate_hypothetical_document(query: str) -> str:
    prompt = (
        "Generate a hypothetical law/article excerpt relevant to the user's legal question. "
        "Return plain text only.\n"
        f"Question: {query}"
    )
    return _invoke_text(prompt)


def step_back_expand(query: str) -> dict[str, str]:
    step_back_question = _generate_step_back_question(query)
    step_back_answer = _answer_step_back_question(step_back_question)
    if step_back_question or step_back_answer:
        expanded_query = f"{query}\n\nStep-back question: {step_back_question}\nStep-back answer: {step_back_answer}"
    else:
        expanded_query = query
    return {
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "expanded_query": expanded_query,
    }


def retrieve_documents(query: str, top_k: int = 5, user_id: str = "") -> dict[str, Any]:
    start_time = time.time()
    print(f"\n{'='*60}")
    print(f"🔍 RAG 检索开始")
    print(f"   查询: {query[:100]}")
    print(f"   用户: {user_id or '全局'}")
    print(f"{'='*60}")

    graph_result = _global_graph_retriever.retrieve(query, top_k=min(3, top_k))
    graph_docs = graph_result.get("docs", [])
    graph_meta = graph_result.get("meta", {})

    print(f"\n📊 图谱检索结果:")
    print(f"   启用: {graph_meta.get('graph_enabled', False)}")
    print(f"   应用: {graph_meta.get('graph_applied', False)}")
    print(f"   命中: {graph_meta.get('graph_hits', 0)}")
    print(f"   查询: {graph_meta.get('graph_query', '')}")
    if graph_docs:
        print(f"   文档: {len(graph_docs)} 条")
        for i, doc in enumerate(graph_docs[:3], 1):
            print(f"     {i}. [{doc.get('graph_type', 'unknown')}] {doc.get('filename', 'N/A')} - 分数: {doc.get('score', 0):.4f}")
    else:
        print(f"   文档: 无")

    cached_result = cache_manager.get(query, top_k)
    if cached_result:
        cached_result["meta"]["cache_hit"] = True
        cached_result["meta"]["execution_time"] = time.time() - start_time
        cached_result["meta"].update(graph_meta)
        print(f"\n💾 缓存命中，跳过向量检索")
        return cached_result

    candidate_k = max(top_k * 3, top_k)
    filter_expr = f"chunk_level == {LEAF_RETRIEVE_LEVEL}"
    if user_id:
        filter_expr = f"{filter_expr} && (user_id == \"{user_id}\" || user_id == \"\")"

    def _finalize(docs: list[dict], meta: dict[str, Any], expire: int | None = None) -> dict[str, Any]:
        result = {
            "docs": _combine_vector_and_graph_docs(docs, graph_docs, top_k),
            "meta": {
                **meta,
                **graph_meta,
                "execution_time": time.time() - start_time,
            },
        }
        cache_manager.set(query, top_k, result, expire=expire)
        return result

    try:
        dense_embeddings = _global_embedding_service.get_embeddings([query])
        dense_embedding = dense_embeddings[0]
        sparse_embedding = _global_embedding_service.get_sparse_embedding(query)
        print(f"\n📊 向量检索:")
        print(f"   候选数量: {candidate_k}")
        print(f"   检索级别: {LEAF_RETRIEVE_LEVEL}")

        retrieved = _global_milvus_manager.hybrid_retrieve(
            dense_embedding=dense_embedding,
            sparse_embedding=sparse_embedding,
            top_k=candidate_k,
            filter_expr=filter_expr,
        )
        print(f"   向量命中: {len(retrieved)} 条")

        reranked, rerank_meta = _rerank_documents(query=query, docs=retrieved, top_k=top_k)
        print(f"   Rerank后: {len(reranked)} 条")

        merged_docs, merge_meta = _auto_merge_documents(docs=reranked, top_k=top_k)
        print(f"   合并后: {len(merged_docs)} 条")

        meta = {
            "retrieval_mode": "hybrid+graph" if graph_meta.get("graph_applied") else "hybrid",
            "candidate_k": candidate_k,
            "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
            "cache_hit": False,
        }
        meta.update(rerank_meta)
        meta.update(merge_meta)

        print(f"\n📊 最终结果合并:")
        print(f"   向量文档: {len(retrieved)} 条")
        print(f"   图谱文档: {len(graph_docs)} 条")
        print(f"   模式: {meta.get('retrieval_mode', 'unknown')}")

        return _finalize(merged_docs, meta)
    except Exception:
        try:
            dense_embeddings = _global_embedding_service.get_embeddings([query])
            dense_embedding = dense_embeddings[0]
            retrieved = _global_milvus_manager.dense_retrieve(
                dense_embedding=dense_embedding,
                top_k=candidate_k,
                filter_expr=filter_expr,
            )
            reranked, rerank_meta = _rerank_documents(query=query, docs=retrieved, top_k=top_k)
            merged_docs, merge_meta = _auto_merge_documents(docs=reranked, top_k=top_k)
            meta = {
                "retrieval_mode": "dense_fallback+graph" if graph_meta.get("graph_applied") else "dense_fallback",
                "candidate_k": candidate_k,
                "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
                "cache_hit": False,
            }
            meta.update(rerank_meta)
            meta.update(merge_meta)
            return _finalize(merged_docs, meta)
        except Exception as exc:
            meta = {
                "rerank_enabled": bool(RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST),
                "rerank_applied": False,
                "rerank_model": RERANK_MODEL,
                "rerank_endpoint": _get_rerank_endpoint(),
                "rerank_error": f"retrieve_failed: {str(exc)[:100]}",
                "retrieval_mode": "graph_only" if graph_meta.get("graph_applied") else "failed",
                "candidate_k": candidate_k,
                "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
                "auto_merge_enabled": AUTO_MERGE_ENABLED,
                "auto_merge_applied": False,
                "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
                "auto_merge_replaced_chunks": 0,
                "auto_merge_steps": 0,
                "candidate_count": 0,
                "cache_hit": False,
            }
            return _finalize([], meta, expire=300)

