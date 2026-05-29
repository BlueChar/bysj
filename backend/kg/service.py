from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy.orm import Session

from ..database import SessionLocal
from ..models import GraphBuildJob
from ..schemas import GraphBuildJobResponse
from .builder import GraphBuilder
from .extractors import summarize_properties
from .neo4j_store import Neo4jGraphStore
from .retriever import GraphRetriever


def _iso(value):
    return value.isoformat() if value else None


def serialize_job(job: GraphBuildJob) -> dict:
    return {
        "job_id": job.id,
        "graph_type": job.graph_type,
        "status": job.status,
        "rebuild": job.rebuild,
        "processed_count": job.processed_count,
        "success_count": job.success_count,
        "error_count": job.error_count,
        "message": job.message,
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
        "selected_documents": getattr(job, 'selected_documents', []) or [],
    }


class GraphService:
    def __init__(self) -> None:
        self.store = Neo4jGraphStore()
        self.builder = GraphBuilder(self.store)
        self.retriever = GraphRetriever(self.store)

    def create_build_job(self, graph_type: str, rebuild: bool, selected_documents: list[str] | None = None) -> dict:
        job_id = uuid4().hex
        db = SessionLocal()
        try:
            now = datetime.utcnow()
            job = GraphBuildJob(
                id=job_id,
                graph_type=graph_type,
                rebuild=rebuild,
                status="pending",
                message="Queued",
                selected_documents=selected_documents or [],
                created_at=now,
                updated_at=now,
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            return serialize_job(job)
        finally:
            db.close()

    def get_job(self, job_id: str) -> dict | None:
        db = SessionLocal()
        try:
            job = db.query(GraphBuildJob).filter(GraphBuildJob.id == job_id).first()
            return serialize_job(job) if job else None
        finally:
            db.close()

    def list_recent_jobs(self, limit: int = 5) -> list[dict]:
        db = SessionLocal()
        try:
            rows = (
                db.query(GraphBuildJob)
                .order_by(GraphBuildJob.created_at.desc())
                .limit(limit)
                .all()
            )
            return [serialize_job(row) for row in rows]
        finally:
            db.close()

    def delete_job(self, job_id: str) -> bool:
        db = SessionLocal()
        try:
            job = db.query(GraphBuildJob).filter(GraphBuildJob.id == job_id).first()
            if not job:
                return False
            db.delete(job)
            db.commit()
            return True
        finally:
            db.close()

    def run_build_job(self, job_id: str) -> None:
        db = SessionLocal()
        try:
            job = db.query(GraphBuildJob).filter(GraphBuildJob.id == job_id).first()
            if not job:
                return
            graph_type = job.graph_type
            rebuild = job.rebuild
            selected_documents = getattr(job, 'selected_documents', None) or []
        finally:
            db.close()

        now = datetime.utcnow()
        self._update_job(job_id, status="running", started_at=now, message="Building graph")

        def on_progress(message: str, processed: int, success: int, errors: int) -> None:
            self._update_job(
                job_id,
                status="running",
                processed_count=processed,
                success_count=success,
                error_count=errors,
                message=message,
            )

        try:
            result = self.builder.build(
                graph_type=graph_type,
                rebuild=rebuild,
                selected_documents=selected_documents,
                progress=on_progress
            )
            finished_at = datetime.utcnow()
            status = "completed" if result["error_count"] == 0 else "completed_with_errors"
            self._update_job(
                job_id,
                status=status,
                processed_count=result["processed_count"],
                success_count=result["success_count"],
                error_count=result["error_count"],
                message=result["message"],
                finished_at=finished_at,
            )
        except Exception as exc:
            self._update_job(
                job_id,
                status="failed",
                message=str(exc),
                finished_at=datetime.utcnow(),
            )

    def get_overview(self) -> dict:
        available, message = self.store.is_available()
        summary = {
            "available": available,
            "node_count": 0,
            "edge_count": 0,
            "law_count": 0,
            "article_count": 0,
            "case_count": 0,
            "authority_count": 0,
            "concept_count": 0,
            "last_jobs": self.list_recent_jobs(),
            "message": message or "",
        }
        if not available:
            return summary
        summary.update(self.store.get_counts())
        return summary

    def search(self, query: str, limit: int = 12) -> dict:
        available, message = self.store.is_available()
        if not available:
            return {
                "query": query,
                "results": [],
                "summary": {"available": False, "message": message or ""},
            }

        rows = self.store.search_nodes(query, limit=limit)
        results = []
        for row in rows:
            node = dict(row["n"])
            labels = row.get("labels") or []
            node_type = labels[0] if labels else "Node"
            label = node.get("title") or node.get("case_title") or node.get("name") or node.get("article_label") or node.get("id")
            results.append(
                {
                    "id": node.get("id"),
                    "label": label,
                    "type": node_type,
                    "summary": summarize_properties(node),
                    "score": float(row.get("score") or 0.0),
                    "properties": node,
                }
            )

        return {
            "query": query,
            "results": results,
            "summary": {"available": available, "message": ""},
        }

    def _update_job(self, job_id: str, **fields) -> None:
        db = SessionLocal()
        try:
            job = db.query(GraphBuildJob).filter(GraphBuildJob.id == job_id).first()
            if not job:
                return
            for key, value in fields.items():
                setattr(job, key, value)
            job.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()
