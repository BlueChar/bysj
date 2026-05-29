from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from .extractors import CaseSemanticExtractor, LawSemanticExtractor
from .neo4j_store import Neo4jGraphStore
from .parsers import (
    ParsedCaseDocument,
    ParsedLawDocument,
    compact_text,
    load_law_source_map,
    make_article_node_id,
    parse_case_file,
    parse_law_file,
    read_text_file,
)


ProgressCallback = Callable[[str, int, int, int], None]


class GraphBuilder:
    def __init__(self, store: Neo4jGraphStore | None = None) -> None:
        base_dir = Path(__file__).resolve().parent.parent.parent
        self.data_dir = base_dir / "data"
        self.laws_dir = self.data_dir / "laws"
        self.cases_dir = self.data_dir / "cases"
        self.law_source_map = load_law_source_map(self.laws_dir / "laws_index.json")
        self.store = store or Neo4jGraphStore()
        self.law_extractor = LawSemanticExtractor()
        self.case_extractor = CaseSemanticExtractor()

    def build(
        self,
        graph_type: str,
        rebuild: bool = False,
        selected_documents: list[str] | None = None,
        progress: ProgressCallback | None = None
    ) -> dict[str, int | str]:
        if hasattr(graph_type, "value"):
            graph_type = graph_type.value

        graph_type = str(graph_type).lower()

        print(">>> normalized graph_type =", graph_type)
        available, message = self.store.is_available()
        if not available:
            raise RuntimeError(message or "Neo4j is unavailable")

        self.store.ensure_schema()
        if rebuild:
            self.store.clear_graph(graph_type)

        processed = 0
        success = 0
        errors = 0

        use_selected = selected_documents and len(selected_documents) > 0

        if graph_type.startswith("law") or graph_type == "all":
            law_files = sorted(self.laws_dir.glob("*.txt"))
            for law_file in law_files:
                if use_selected and law_file.name not in selected_documents:
                    continue

                processed += 1
                try:
                    parsed = parse_law_file(law_file, self.law_source_map)
                    self._upsert_law(parsed, progress, processed, success, errors)
                    success += 1
                    if progress:
                        progress(f"Built law graph for {law_file.name}", processed, success, errors)
                except Exception as exc:
                    errors += 1
                    if progress:
                        progress(f"Failed building law graph for {law_file.name}: {exc}", processed, success, errors)

        if str(graph_type) in {"case", "all"}:
            case_files = sorted(self.cases_dir.glob("*.txt"))
            for case_file in case_files:
                if use_selected and case_file.name not in selected_documents:
                    continue

                processed += 1
                try:
                    parsed = parse_case_file(case_file)
                    self._upsert_case(parsed, progress, processed, success, errors)
                    success += 1
                    if progress:
                        progress(f"Built case graph for {case_file.name}", processed, success, errors)
                except Exception as exc:
                    errors += 1
                    if progress:
                        progress(f"Failed building case graph for {case_file.name}: {exc}", processed, success, errors)

        return {
            "processed_count": processed,
            "success_count": success,
            "error_count": errors,
            "message": f"Build finished for {graph_type}" + (f" (selected {processed} files)" if use_selected else ""),
        }

    def _upsert_law(self, parsed: ParsedLawDocument, progress: ProgressCallback | None = None, processed: int = 0, success: int = 0, errors: int = 0) -> None:
        nodes = [
            {
                "label": "Law",
                "id": parsed.id,
                "properties": {
                    "id": parsed.id,
                    "title": parsed.title,
                    "file_path": parsed.file_path,
                    "source_url": parsed.source_url,
                    "article_count": len(parsed.articles),
                },
            }
        ]
        relationships: list[dict] = []

        previous_article_id = ""
        for idx, article in enumerate(parsed.articles):
            nodes.append(
                {
                    "label": "LawArticle",
                    "id": article.id,
                    "properties": {
                        "id": article.id,
                        "law_id": article.law_id,
                        "law_title": article.law_title,
                        "article_label": article.article_label,
                        "article_order": article.article_order,
                        "text": article.text,
                        "title": f"{article.law_title} {article.article_label}",
                        "source_url": article.source_url,
                    },
                }
            )
            relationships.append(
                {
                    "source_label": "Law",
                    "source_id": parsed.id,
                    "target_label": "LawArticle",
                    "target_id": article.id,
                    "type": "HAS_ARTICLE",
                    "properties": {"order": article.article_order},
                }
            )
            if previous_article_id:
                relationships.append(
                    {
                        "source_label": "LawArticle",
                        "source_id": previous_article_id,
                        "target_label": "LawArticle",
                        "target_id": article.id,
                        "type": "NEXT_ARTICLE",
                        "properties": {},
                    }
                )
            previous_article_id = article.id

            kg_llm_enabled = os.getenv("KG_ENABLE_LLM", "true").lower() == "true"
            semantic = self.law_extractor.extract(article.law_title, article.article_label, article.text, use_llm=kg_llm_enabled)
            
            if progress and kg_llm_enabled and semantic.legal_concepts:
                progress(f"  LLM提取条款概念: {article.article_label} -> {semantic.legal_concepts[:3]}", processed, success, errors)
            for concept in semantic.legal_concepts:
                concept_id = f"legal_concept:{concept}"
                nodes.append(
                    {
                        "label": "LegalConcept",
                        "id": concept_id,
                        "properties": {"id": concept_id, "name": concept, "summary": concept},
                    }
                )
                relationships.append(
                    {
                        "source_label": "LawArticle",
                        "source_id": article.id,
                        "target_label": "LegalConcept",
                        "target_id": concept_id,
                        "type": "MENTIONS_CONCEPT",
                        "properties": {},
                    }
                )

            for penalty in semantic.penalty_types:
                penalty_id = f"penalty_type:{penalty}"
                nodes.append(
                    {
                        "label": "PenaltyType",
                        "id": penalty_id,
                        "properties": {"id": penalty_id, "name": penalty, "summary": penalty},
                    }
                )
                relationships.append(
                    {
                        "source_label": "LawArticle",
                        "source_id": article.id,
                        "target_label": "PenaltyType",
                        "target_id": penalty_id,
                        "type": "PROVIDES_PENALTY",
                        "properties": {},
                    }
                )

            for procedure in semantic.procedure_concepts:
                procedure_id = f"procedure_concept:{procedure}"
                nodes.append(
                    {
                        "label": "ProcedureConcept",
                        "id": procedure_id,
                        "properties": {"id": procedure_id, "name": procedure, "summary": procedure},
                    }
                )
                relationships.append(
                    {
                        "source_label": "LawArticle",
                        "source_id": article.id,
                        "target_label": "ProcedureConcept",
                        "target_id": procedure_id,
                        "type": "DESCRIBES_PROCEDURE",
                        "properties": {},
                    }
                )

        self.store.upsert_nodes(nodes)
        self.store.upsert_relationships(relationships)

    def _upsert_case(self, parsed: ParsedCaseDocument, progress: ProgressCallback | None = None, processed: int = 0, success: int = 0, errors: int = 0) -> None:
        raw_text = read_text_file(Path(parsed.file_path))
        
        kg_llm_enabled = os.getenv("KG_ENABLE_LLM", "true").lower() == "true"
        
        if progress:
            progress(f"  LLM提取案件语义信息...", processed, success, errors)
        
        semantic = self.case_extractor.extract(parsed.case_title, raw_text, use_llm=kg_llm_enabled)
        
        if progress and kg_llm_enabled and semantic.violation_concepts:
            progress(f"  LLM提取违法行为: {semantic.violation_concepts[:3]}", processed, success, errors)

        nodes = [
            {
                "label": "Case",
                "id": parsed.id,
                "properties": {
                    "id": parsed.id,
                    "case_title": parsed.case_title,
                    "case_number": parsed.case_number,
                    "authority": parsed.authority,
                    "decision_date": parsed.decision_date,
                    "file_path": parsed.file_path,
                    "fact_excerpt": parsed.fact_excerpt,
                    "source_excerpt": parsed.source_excerpt,
                    "summary": semantic.summary or parsed.fact_excerpt,
                    "title": parsed.case_title,
                },
            }
        ]
        relationships: list[dict] = []

        if parsed.authority:
            authority_id = f"authority:{parsed.authority}"
            nodes.append(
                {
                    "label": "Authority",
                    "id": authority_id,
                    "properties": {"id": authority_id, "name": parsed.authority, "summary": parsed.authority},
                }
            )
            relationships.append(
                {
                    "source_label": "Case",
                    "source_id": parsed.id,
                    "target_label": "Authority",
                    "target_id": authority_id,
                    "type": "DECIDED_BY",
                    "properties": {},
                }
            )

        for party_name in parsed.party_names:
            party_id = f"party:{party_name}"
            nodes.append(
                {
                    "label": "Party",
                    "id": party_id,
                    "properties": {"id": party_id, "name": party_name, "summary": party_name},
                }
            )
            relationships.append(
                {
                    "source_label": "Case",
                    "source_id": parsed.id,
                    "target_label": "Party",
                    "target_id": party_id,
                    "type": "INVOLVES_PARTY",
                    "properties": {},
                }
            )

        decision_id = f"penalty_decision:{parsed.id}"
        total_fine = sum(item.amount for item in parsed.penalties if item.kind == "罚款")
        total_confiscation = sum(item.amount for item in parsed.penalties if item.kind != "罚款")
        nodes.append(
            {
                "label": "PenaltyDecision",
                "id": decision_id,
                "properties": {
                    "id": decision_id,
                    "fine_amount": total_fine,
                    "confiscation_amount": total_confiscation,
                    "items": ", ".join(item.raw_text for item in parsed.penalties),
                    "summary": parsed.fact_excerpt,
                },
            }
        )
        relationships.append(
            {
                "source_label": "Case",
                "source_id": parsed.id,
                "target_label": "PenaltyDecision",
                "target_id": decision_id,
                "type": "RESULTED_IN",
                "properties": {},
            }
        )

        for citation in parsed.citations:
            relationships.append(
                {
                    "source_label": "Case",
                    "source_id": parsed.id,
                    "target_label": "LawArticle",
                    "target_id": citation.article_id,
                    "type": "CITES_ARTICLE",
                    "properties": {
                        "law_title": citation.law_title,
                        "article_label": citation.article_label,
                    },
                }
            )

        for concept in semantic.violation_concepts:
            concept_id = f"legal_concept:{concept}"
            nodes.append(
                {
                    "label": "LegalConcept",
                    "id": concept_id,
                    "properties": {"id": concept_id, "name": concept, "summary": concept},
                }
            )
            relationships.append(
                {
                    "source_label": "Case",
                    "source_id": parsed.id,
                    "target_label": "LegalConcept",
                    "target_id": concept_id,
                    "type": "INVOLVES_CONCEPT",
                    "properties": {},
                }
            )

        self.store.upsert_nodes(nodes)
        self.store.upsert_relationships(relationships)
