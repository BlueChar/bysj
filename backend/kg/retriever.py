from __future__ import annotations

from typing import Any

from .extractors import summarize_properties
from .neo4j_store import Neo4jGraphStore
from .parsers import compact_text, extract_query_terms
from .query_analyzer import analyze_query, QueryAnalysis


class GraphRetriever:
    def __init__(self, store: Neo4jGraphStore | None = None) -> None:
        self.store = store or Neo4jGraphStore()

    def retrieve(self, query: str, top_k: int = 3) -> dict[str, Any]:
        available, message = self.store.is_available()
        if not available:
            return {
                "docs": [],
                "meta": {
                    "graph_enabled": False,
                    "graph_applied": False,
                    "graph_hits": 0,
                    "graph_query": query,
                    "graph_relation_paths": [],
                    "graph_error": message,
                },
            }

        analysis = analyze_query(query)
        
        # 使用扩展关键词构建查询
        expanded_keywords = analysis.expanded_keywords or analysis.keywords
        search_query = compact_text(" ".join(expanded_keywords[:10])) or compact_text(query)
        
        print(f"🔍 图谱检索查询: {search_query}")
        print(f"📍 抽取的实体: {[e.name for e in analysis.entities]}")
        print(f"🔑 扩展关键词: {expanded_keywords}")
        
        records = self._smart_search(analysis, search_query, limit=max(top_k * 3, top_k))

        docs: list[dict[str, Any]] = []
        relation_paths: list[str] = []
        seen_ids: set[str] = set()
        for record in records:
            node = dict(record["n"])
            node_id = node.get("id")
            if not node_id or node_id in seen_ids:
                continue
            seen_ids.add(node_id)
            labels = record.get("labels") or []
            node_type = labels[0] if labels else "Node"
            summary = summarize_properties(node)
            filename = node.get("law_title") or node.get("title") or node.get("case_title") or node.get("name") or node_id
            page_number = node.get("article_label") or node.get("decision_date") or ""
            relation_path = f"{node_type}:{filename}"
            relation_paths.append(relation_path)
            docs.append(
                {
                    "filename": filename,
                    "page_number": page_number,
                    "text": summary,
                    "score": float(record.get("score") or 0.0),
                    "source_type": "graph",
                    "graph_type": "law" if node_type in {"Law", "LawArticle"} else "case",
                    "node_id": node_id,
                    "path_score": float(record.get("score") or 0.0),
                    "relation_path": relation_path,
                }
            )
            if len(docs) >= top_k:
                break

        print(f"📊 图谱检索结果: {len(docs)} 个文档")
        for doc in docs[:3]:
            print(f"  - {doc.get('filename')} (score: {doc.get('score'):.2f})")

        return {
            "docs": docs,
            "meta": {
                "graph_enabled": True,
                "graph_applied": bool(docs),
                "graph_hits": len(docs),
                "graph_query": search_query,
                "graph_relation_paths": relation_paths[:top_k],
                "graph_error": "",
                "intent": analysis.intent,
                "entities": [{"name": e.name, "type": e.type} for e in analysis.entities],
            },
        }

    def _smart_search(self, analysis: QueryAnalysis, query: str, limit: int) -> list[dict]:
        entities = analysis.entities
        intent = analysis.intent
        
        results = []
        
        # 策略1: 通过实体搜索
        if entities:
            entity_queries = []
            
            for entity in entities:
                if entity.type == "Law":
                    # 使用实体的所有同义词进行搜索
                    search_str = " ".join(entity.synonyms) if entity.synonyms else entity.name
                    entity_queries.append(("Law", search_str))
                elif entity.type == "LawArticle":
                    entity_queries.append(("LawArticle", entity.name))
                elif entity.type == "LegalConcept":
                    search_str = " ".join(entity.synonyms) if entity.synonyms else entity.name
                    entity_queries.append(("LegalConcept", search_str))
                elif entity.type == "Case":
                    entity_queries.append(("Case", entity.name))
            
            if entity_queries:
                per_entity_limit = max(limit // len(entity_queries), 5)
                for entity_type, entity_name in entity_queries:
                    entity_results = self.store.search_by_entity(entity_type, entity_name, limit=per_entity_limit)
                    results.extend(entity_results)
        
        # 策略2: 如果实体搜索结果不够，使用关键词搜索
        if len(results) < limit:
            keyword_results = self.store.search_nodes(query, limit=limit - len(results))
            results.extend(keyword_results)
        
        # 策略3: 如果还是不够，获取所有相关节点
        if len(results) < limit:
            # 如果有案例实体，尝试获取所有案例
            if any(e.type == "Case" for e in entities):
                try:
                    all_cases = self.store.run("MATCH (n:Case) RETURN n, 0.85 AS score LIMIT $limit", {"limit": limit})
                    results.extend(all_cases)
                except Exception:
                    pass
            
            # 如果有法律概念，尝试获取相关法条
            if any(e.type == "LegalConcept" for e in entities):
                try:
                    all_articles = self.store.run("MATCH (n:LawArticle) RETURN n, 0.95 AS score LIMIT $limit", {"limit": limit})
                    results.extend(all_articles)
                except Exception:
                    pass
        
        # 去重和排序
        seen_node_ids = set()
        unique_results = []
        for result in results:
            node = result.get("n", {})
            node_id = node.get("id")
            if node_id and node_id not in seen_node_ids:
                seen_node_ids.add(node_id)
                unique_results.append(result)
        
        # 按分数排序
        unique_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        
        return unique_results[:limit]