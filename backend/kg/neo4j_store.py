from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

from dotenv import load_dotenv

try:
    from neo4j import GraphDatabase
except ImportError:  # pragma: no cover
    GraphDatabase = None


load_dotenv()


NODE_LABELS = (
    "Law",
    "LawArticle",
    "LegalConcept",
    "PenaltyType",
    "ProcedureConcept",
    "Case",
    "Authority",
    "Party",
    "PenaltyDecision",
)


class Neo4jGraphStore:
    def __init__(self) -> None:
        self.uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.username = os.getenv("NEO4J_USERNAME", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "password")
        self._driver = None

    def _enabled(self) -> bool:
        return GraphDatabase is not None and bool(self.uri and self.username and self.password)

    def _driver_or_raise(self):
        if not self._enabled():
            raise RuntimeError("Neo4j driver or credentials are unavailable")
        if self._driver is None:
            self._driver = GraphDatabase.driver(self.uri, auth=(self.username, self.password))
        return self._driver

    def is_available(self) -> tuple[bool, str]:
        try:
            self._driver_or_raise().verify_connectivity()
            return True, ""
        except Exception as exc:  # pragma: no cover - depends on external service
            message = str(exc)
            lowered = message.lower()
            if "unauthorized" in lowered or "authentication failure" in lowered:
                return False, f"Neo4j authentication failed for {self.username}@{self.uri}. Please verify NEO4J_USERNAME and NEO4J_PASSWORD."
            return False, message

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def run(self, query: str, parameters: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        driver = self._driver_or_raise()
        with driver.session() as session:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]

    def ensure_schema(self) -> None:
        for label in NODE_LABELS:
            self.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    def clear_graph(self, graph_type: str) -> None:
        if graph_type == "law":
            self.run(
                """
                MATCH (n)
                WHERE n:Law OR n:LawArticle
                DETACH DELETE n
                """
            )
            self.run(
                """
                MATCH (n)
                WHERE (n:LegalConcept OR n:PenaltyType OR n:ProcedureConcept)
                  AND NOT ()--(n)
                DELETE n
                """
            )
            return

        if graph_type == "case":
            self.run(
                """
                MATCH (n)
                WHERE n:Case OR n:Authority OR n:Party OR n:PenaltyDecision
                DETACH DELETE n
                """
            )
            self.run(
                """
                MATCH (n)
                WHERE (n:LegalConcept OR n:PenaltyType OR n:ProcedureConcept)
                  AND NOT ()--(n)
                DELETE n
                """
            )
            return

        self.run("MATCH (n) DETACH DELETE n")

    def upsert_nodes(self, rows: list[dict[str, Any]]) -> None:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[row["label"]].append(row)

        for label, label_rows in grouped.items():
            self.run(
                f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{id: row.id}})
                SET n += row.properties
                """,
                {"rows": label_rows},
            )

    def upsert_relationships(self, rows: list[dict[str, Any]]) -> None:
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[(row["source_label"], row["target_label"], row["type"])].append(row)

        for (source_label, target_label, rel_type), rel_rows in grouped.items():
            self.run(
                f"""
                UNWIND $rows AS row
                MATCH (source:{source_label} {{id: row.source_id}})
                MATCH (target:{target_label} {{id: row.target_id}})
                MERGE (source)-[rel:{rel_type}]->(target)
                SET rel += row.properties
                """,
                {"rows": rel_rows},
            )

    def get_counts(self) -> dict[str, int]:
        counters = {
            "node_count": 0,
            "edge_count": 0,
            "law_count": 0,
            "article_count": 0,
            "case_count": 0,
            "authority_count": 0,
            "concept_count": 0,
        }
        counters["node_count"] = self.run("MATCH (n) RETURN count(n) AS count")[0]["count"]
        counters["edge_count"] = self.run("MATCH ()-[r]->() RETURN count(r) AS count")[0]["count"]
        counters["law_count"] = self.run("MATCH (n:Law) RETURN count(n) AS count")[0]["count"]
        counters["article_count"] = self.run("MATCH (n:LawArticle) RETURN count(n) AS count")[0]["count"]
        counters["case_count"] = self.run("MATCH (n:Case) RETURN count(n) AS count")[0]["count"]
        counters["authority_count"] = self.run("MATCH (n:Authority) RETURN count(n) AS count")[0]["count"]
        concept_count = self.run(
            """
            MATCH (n)
            WHERE n:LegalConcept OR n:PenaltyType OR n:ProcedureConcept
            RETURN count(n) AS count
            """
        )[0]["count"]
        counters["concept_count"] = concept_count
        return counters

    def search_nodes(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        """搜索节点 - 使用宽松匹配策略"""
        lowered = (query or "").strip().lower()
        if not lowered:
            return []
        
        # 将查询拆分成单个关键词
        keywords = [kw.strip() for kw in re.split(r'[\s，,。；;]+', lowered) if kw.strip()]
        
        # 如果关键词太多，保留前5个
        keywords = keywords[:5]
        
        # 构建动态查询
        search_queries = []
        
        for idx, keyword in enumerate(keywords):
            # 为每个关键词构建子查询
            search_queries.append(f"""
                MATCH (n:Law)
                WHERE toLower(n.title) CONTAINS $keyword{idx}
                RETURN n, 1.0 AS score
                UNION
                MATCH (n:LawArticle)
                WHERE toLower(n.article_label) CONTAINS $keyword{idx}
                   OR toLower(n.text) CONTAINS $keyword{idx}
                   OR toLower(n.law_title) CONTAINS $keyword{idx}
                RETURN n, 0.95 AS score
                UNION
                MATCH (n:Case)
                WHERE toLower(n.case_title) CONTAINS $keyword{idx}
                   OR toLower(n.case_number) CONTAINS $keyword{idx}
                   OR toLower(n.fact_excerpt) CONTAINS $keyword{idx}
                RETURN n, 0.9 AS score
                UNION
                MATCH (n:Authority)
                WHERE toLower(n.name) CONTAINS $keyword{idx}
                RETURN n, 0.7 AS score
                UNION
                MATCH (n:LegalConcept)
                WHERE toLower(n.name) CONTAINS $keyword{idx}
                RETURN n, 0.8 AS score
            """)
        
        # 合并所有子查询
        full_query = "\nUNION\n".join(search_queries)
        
        # 构建最终查询 - 合并结果，去重，并根据匹配的关键词数量调整分数
        final_query = f"""
            CALL {{
                {full_query}
            }}
            WITH labels(n) AS labels, n, score
            WITH labels, n, sum(score) AS total_score, count(*) AS match_count
            ORDER BY match_count DESC, total_score DESC, coalesce(n.title, n.name, n.case_title, n.article_label)
            LIMIT $limit
            RETURN labels, n, total_score AS score
        """
        
        # 构建参数字典
        params = {"limit": limit}
        for idx, keyword in enumerate(keywords):
            params[f"keyword{idx}"] = keyword
        
        try:
            return self.run(final_query, params)
        except Exception:
            # 如果复杂查询失败，回退到简单查询
            return self._simple_search(lowered, limit)

    def _simple_search(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        """简单回退搜索"""
        lowered = (query or "").strip().lower()
        return self.run(
            """
            CALL {
              MATCH (n:Law)
              RETURN n, 1.0 AS score
              UNION
              MATCH (n:LawArticle)
              RETURN n, 0.95 AS score
              UNION
              MATCH (n:Case)
              RETURN n, 0.9 AS score
              UNION
              MATCH (n:LegalConcept)
              RETURN n, 0.8 AS score
            }
            RETURN labels(n) AS labels, n, score
            LIMIT $limit
            """,
            {"limit": limit},
        )

    def search_by_entity(self, entity_type: str, entity_name: str, limit: int = 12) -> list[dict]:
        """按实体搜索 - 支持同义词扩展"""
        lowered = (entity_name or "").strip().lower()
        if not lowered:
            return []
        
        # 将查询拆分成关键词
        keywords = [kw.strip() for kw in re.split(r'[\s，,。；;]+', lowered) if kw.strip()]
        keywords = keywords[:5]
        
        queries = {
            "Law": self._build_entity_query("Law", "title", keywords),
            "LawArticle": self._build_article_query(keywords),
            "LegalConcept": self._build_entity_query("LegalConcept", "name", keywords),
            "Case": self._build_case_query(keywords),
        }

        cypher_query = queries.get(entity_type)
        if not cypher_query:
            return self.search_nodes(entity_name, limit)
        
        # 构建参数
        params = {"limit": limit}
        for idx, keyword in enumerate(keywords):
            params[f"keyword{idx}"] = keyword
        
        try:
            return self.run(cypher_query, params)
        except Exception:
            # 回退到简单搜索
            return self._simple_search(entity_name, limit)
    
    def _build_entity_query(self, label: str, field: str, keywords: list[str]) -> str:
        """构建实体查询"""
        if not keywords:
            return f"MATCH (n:{label}) RETURN n, 1.0 AS score LIMIT $limit"
        
        # 构建OR条件
        conditions = []
        for idx, _ in enumerate(keywords):
            conditions.append(f"toLower(n.{field}) CONTAINS $keyword{idx}")
        
        condition_str = " OR ".join(conditions)
        
        return f"""
            MATCH (n:{label})
            WHERE {condition_str}
            RETURN n, 1.0 AS score
            ORDER BY score DESC
            LIMIT $limit
        """
    
    def _build_article_query(self, keywords: list[str]) -> str:
        """构建法条查询"""
        if not keywords:
            return "MATCH (n:LawArticle) RETURN n, 0.95 AS score LIMIT $limit"
        
        conditions = []
        for idx, _ in enumerate(keywords):
            conditions.append(f"""
                (toLower(n.article_label) CONTAINS $keyword{idx}
                 OR toLower(n.law_title) CONTAINS $keyword{idx}
                 OR toLower(n.text) CONTAINS $keyword{idx})
            """)
        
        condition_str = " OR ".join(conditions)
        
        return f"""
            MATCH (n:LawArticle)
            WHERE {condition_str}
            RETURN n, 0.95 AS score
            ORDER BY score DESC, n.law_title, n.article_label
            LIMIT $limit
        """
    
    def _build_case_query(self, keywords: list[str]) -> str:
        """构建案例查询"""
        if not keywords:
            return "MATCH (n:Case) RETURN n, 0.85 AS score LIMIT $limit"
        
        conditions = []
        for idx, _ in enumerate(keywords):
            conditions.append(f"""
                (toLower(n.case_title) CONTAINS $keyword{idx}
                 OR toLower(n.case_number) CONTAINS $keyword{idx}
                 OR toLower(n.fact_excerpt) CONTAINS $keyword{idx})
            """)
        
        condition_str = " OR ".join(conditions)
        
        return f"""
            MATCH (n:Case)
            WHERE {condition_str}
            RETURN n, 0.85 AS score
            ORDER BY score DESC, n.case_title
            LIMIT $limit
        """

    def get_subgraph(self, node_ids: list[str], hops: int = 1, limit: int = 80) -> dict[str, list[dict[str, Any]]]:
        if not node_ids:
            return {"nodes": [], "edges": []}

        nodes = self.run(
            """
            MATCH (n)
            WHERE n.id IN $node_ids
            RETURN labels(n) AS labels, n
            """,
            {"node_ids": node_ids},
        )

        one_hop_edges = self.run(
            """
            MATCH (n)-[r]-(m)
            WHERE n.id IN $node_ids
            RETURN DISTINCT
              labels(n) AS source_labels,
              n AS source,
              type(r) AS rel_type,
              properties(r) AS rel_props,
              labels(m) AS target_labels,
              m AS target
            LIMIT $limit
            """,
            {"node_ids": node_ids, "limit": limit},
        )

        all_nodes: dict[str, dict[str, Any]] = {row["n"]["id"]: row for row in nodes}
        edges = list(one_hop_edges)

        if hops > 1:
            neighbor_ids = [row["target"]["id"] for row in one_hop_edges if row["target"]["id"] not in all_nodes]
            if neighbor_ids:
                extra_nodes = self.run(
                    """
                    MATCH (n)
                    WHERE n.id IN $node_ids
                    RETURN labels(n) AS labels, n
                    """,
                    {"node_ids": neighbor_ids},
                )
                for row in extra_nodes:
                    all_nodes[row["n"]["id"]] = row

                extra_edges = self.run(
                    """
                    MATCH (n)-[r]-(m)
                    WHERE n.id IN $node_ids
                    RETURN DISTINCT
                      labels(n) AS source_labels,
                      n AS source,
                      type(r) AS rel_type,
                      properties(r) AS rel_props,
                      labels(m) AS target_labels,
                      m AS target
                    LIMIT $limit
                    """,
                    {"node_ids": neighbor_ids, "limit": limit},
                )
                edges.extend(extra_edges)
                for row in extra_edges:
                    all_nodes.setdefault(row["target"]["id"], {"labels": row["target_labels"], "n": row["target"]})
                    all_nodes.setdefault(row["source"]["id"], {"labels": row["source_labels"], "n": row["source"]})

        return {"nodes": list(all_nodes.values()), "edges": edges}
