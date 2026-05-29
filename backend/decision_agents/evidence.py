"""
证据检索智能体 - 调用检索API获取法规和案例
"""
from __future__ import annotations

from typing import Any, List
from ..rag_utils import retrieve_documents


class EvidenceItem:
    """证据项"""
    def __init__(self, **kwargs):
        self.id = kwargs.get("id", "")
        self.title = kwargs.get("title", "")
        self.content = kwargs.get("content", "")
        self.source_type = kwargs.get("source_type", "vector")
        self.graph_type = kwargs.get("graph_type", "")
        self.node_id = kwargs.get("node_id", "")
        self.chunk_id = kwargs.get("chunk_id", "")
        self.page_number = kwargs.get("page_number", "")
        self.confidence = kwargs.get("confidence", 0.0)
        self.graph_path = kwargs.get("graph_path", "")
        self.metadata = kwargs.get("metadata", {})

    def to_dict(self):
        return {
            "id": self.id,
            "title": self.title,
            "content": self.content,
            "source_type": self.source_type,
            "graph_type": self.graph_type,
            "node_id": self.node_id,
            "chunk_id": self.chunk_id,
            "page_number": self.page_number,
            "confidence": self.confidence,
            "graph_path": self.graph_path,
            "metadata": self.metadata,
        }


class EvidenceRetriever:
    """证据检索智能体 - 调用混合检索API"""

    def retrieve(self, query: str, purpose: str = "law", top_k: int = 5) -> dict[str, Any]:
        """检索证据"""
        try:
            result = retrieve_documents(query, top_k=top_k)
        except Exception as exc:
            return {
                "query": query,
                "purpose": purpose,
                "items": [],
                "meta": {"error": str(exc), "degraded": True},
            }
        
        docs = result.get("docs", []) if isinstance(result, dict) else []
        meta = result.get("meta", {}) if isinstance(result, dict) else {}
        
        evidence = []
        for index, doc in enumerate(docs, 1):
            source_type = doc.get("source_type") or "vector"
            title = doc.get("filename") or doc.get("law_title") or doc.get("case_title") or f"证据 {index}"
            score = doc.get("rerank_score", doc.get("score", 0.0))
            
            try:
                confidence = float(score or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
            confidence = confidence if confidence <= 1 else min(confidence / 100, 1)
            
            evidence.append(EvidenceItem(
                id=doc.get("node_id") or doc.get("chunk_id") or f"{purpose}:{index}:{title}",
                title=title,
                content=doc.get("text") or "",
                source_type=source_type,
                graph_type=doc.get("graph_type") or "",
                node_id=doc.get("node_id") or "",
                chunk_id=doc.get("chunk_id") or "",
                page_number=str(doc.get("page_number") or ""),
                confidence=confidence,
                graph_path=doc.get("relation_path") or "",
                metadata={k: v for k, v in doc.items() if k not in {"text"}},
            ).to_dict())
        
        return {
            "query": query,
            "purpose": purpose,
            "items": evidence,
            "meta": meta,
        }

    def retrieve_laws(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """检索法规"""
        return self.retrieve(query, purpose="law", top_k=top_k)

    def retrieve_cases(self, query: str, top_k: int = 5) -> dict[str, Any]:
        """检索案例"""
        return self.retrieve(query, purpose="case", top_k=top_k)
