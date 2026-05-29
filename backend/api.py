from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy.orm import Session

from .agent import chat_with_agent, chat_with_agent_stream, storage
# from .agents.interaction_agent import interaction_agent  # 已删除
from .auth import (
    authenticate_user,
    create_access_token,
    get_current_user,
    get_db,
    get_password_hash,
    require_admin,
    resolve_role,
)
from .decision_agents import LegalDecisionOrchestrator
from .document_loader import DocumentLoader
from .embedding import EmbeddingService
from .kg import graph_service
from .milvus_client import MilvusManager
from .milvus_writer import MilvusWriter
from .models import ChatMessage, ChatSession, User

from .parent_chunk_store import ParentChunkStore
from .schemas import (
    AuthResponse,
    ChatRequest,
    ChatResponse,
    CurrentUserResponse,
    DecisionRunResponse,
    DecisionRunResumeRequest,
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
    GraphBuildJobResponse,
    GraphBuildRequest,
    GraphBuildSourceResponse,
    GraphSearchResponse,
    GraphSummaryResponse,
    GraphVisualizationResponse,
    GraphNode,
    GraphEdge,
    LoginRequest,
    MessageInfo,
    RegisterRequest,
    SessionDeleteResponse,
    SessionDetailResponse,
    SessionInfo,
    SessionListResponse,
    SessionMessagesResponse,
    GraphSearchItem,
    UserListResponse,
    UserResponse,
    UserSessionsResponse,
    UserUpdateRequest,
)
from .tools import get_last_retrieved_docs


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
UPLOAD_DIR = DATA_DIR / "documents"

loader = DocumentLoader()
parent_chunk_store = ParentChunkStore()
milvus_manager = MilvusManager()
embedding_service = EmbeddingService()
milvus_writer = MilvusWriter(embedding_service=embedding_service, milvus_manager=milvus_manager)
legal_decision_orchestrator = LegalDecisionOrchestrator()

router = APIRouter()


def _format_final_report(report: dict[str, Any]) -> str:
    lines = ["# Case Analysis Report", ""]

    case_summary = report.get("case_summary") or {}
    if case_summary:
        lines.extend(
            [
                "## Case Summary",
                f"- Case Type: {case_summary.get('case_type', 'TBD')}",
                f"- Time: {case_summary.get('occurrence_time', 'TBD')}",
                f"- Location: {case_summary.get('location', 'TBD')}",
                f"- Subject: {case_summary.get('subject', 'TBD')}",
                f"- Object: {case_summary.get('object', 'TBD')}",
                f"- Severity: {case_summary.get('severity', 'TBD')}",
                f"- Harm: {case_summary.get('harm_consequences', 'TBD')}",
                f"- Subjective State: {case_summary.get('subjective_state', 'TBD')}",
                "",
            ]
        )

    legal_basis = report.get("legal_basis") or {}
    if legal_basis:
        lines.append("## Legal Basis")
        for index, law in enumerate(legal_basis.get("relevant_laws") or [], 1):
            lines.append(f"{index}. **{law.get('law_name', 'Unknown')} {law.get('article', '')}**")
            if law.get("content"):
                lines.append(f"   {law['content']}")
            if law.get("applicability"):
                lines.append(f"   Applicability: {law['applicability']}")
            if law.get("match_reason"):
                lines.append(f"   Match Reason: {law['match_reason']}")
        if legal_basis.get("penalty_standards"):
            lines.append(f"- Penalty Standards: {legal_basis['penalty_standards']}")
        lines.append("")

    case_refs = report.get("case_references") or {}
    if case_refs:
        lines.append("## Similar Cases")
        for index, item in enumerate(case_refs.get("similar_cases") or [], 1):
            lines.append(f"{index}. **{item.get('case_name', 'Unknown')}** ({item.get('case_id', 'N/A')})")
            if item.get("facts"):
                lines.append(f"   Facts: {item['facts']}")
            if item.get("verdict"):
                lines.append(f"   Verdict: {item['verdict']}")
            if item.get("key_points"):
                lines.append(f"   Key Points: {item['key_points']}")
        if case_refs.get("comparison_analysis"):
            lines.append(f"- Comparison Analysis: {case_refs['comparison_analysis']}")
        lines.append("")

    penalty = report.get("penalty_suggestion") or {}
    if penalty:
        lines.extend(
            [
                "## Penalty Suggestion",
                f"- Suggested Penalty: {penalty.get('suggested_penalty', 'TBD')}",
                f"- Penalty Range: {penalty.get('penalty_range', 'TBD')}",
                f"- Calculation Basis: {penalty.get('calculation_basis', 'TBD')}",
            ]
        )
        considerations = penalty.get("considerations") or []
        if considerations:
            lines.append("- Considerations:")
            lines.extend([f"  - {item}" for item in considerations])
        alternatives = penalty.get("alternative_options") or []
        if alternatives:
            lines.append("- Alternative Options:")
            for item in alternatives:
                lines.append(f"  - {item.get('option', 'Option')}: {item.get('reason', '')}")
        lines.append("")

    return "\n".join(lines).strip()


def _save_multi_turn(
    *,
    user_id: str,
    session_id: str,
    user_message: str,
    ai_message: str,
    agent_mode: str,
    rag_trace: dict[str, Any] | None = None,
) -> None:
    history = storage.load(user_id, session_id)
    history.append(HumanMessage(content=user_message))
    history.append(AIMessage(content=ai_message))
    extra_message_data = [None] * (len(history) - 1) + [{"rag_trace": rag_trace}]
    storage.save(
        user_id,
        session_id,
        history,
        metadata={"agent_mode": agent_mode},
        extra_message_data=extra_message_data,
    )


def _build_multi_rag_trace(
    rag_steps: list[dict[str, Any]],
    retrieved_docs: list[dict[str, Any]],
    final_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tool_used": True,
        "tool_name": "legal_decision_orchestrator",
        "rag_steps": rag_steps,
        "retrieved_docs": retrieved_docs,
        "graph_enabled": None,
        "graph_applied": None,
        "graph_hits": None,
        "graph_query": None,
        "graph_relation_paths": None,
        "final_report": final_report or {},
    }


def _build_decision_trace(result: dict[str, Any]) -> dict[str, Any]:
    trace = result.get("rag_trace") or {}
    trace.setdefault("tool_used", True)
    trace.setdefault("tool_name", "legal_decision_orchestrator")
    trace.setdefault("rag_steps", [])
    trace.setdefault("retrieved_docs", [])
    return trace


def _session_metadata(user_id: str, session_id: str, agent_mode: str) -> dict[str, Any]:
    return storage.upsert_session_metadata(user_id, session_id, {"agent_mode": agent_mode})


def _parse_orchestrator_chunk(chunk: str) -> dict[str, Any] | None:
    if not chunk.startswith("data: "):
        return None
    payload = chunk[6:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        return None


@router.post("/auth/register", response_model=AuthResponse)
async def register(request: RegisterRequest, db: Session = Depends(get_db)):
    username = (request.username or "").strip()
    password = (request.password or "").strip()
    if not username or not password:
        raise HTTPException(status_code=400, detail="Username and password are required")

    exists = db.query(User).filter(User.username == username).first()
    if exists:
        raise HTTPException(status_code=409, detail="Username already exists")

    role = resolve_role(request.role, request.admin_code)
    user = User(username=username, password_hash=get_password_hash(password), role=role)
    db.add(user)
    db.commit()

    token = create_access_token(username=username, role=role)
    return AuthResponse(access_token=token, username=username, role=role)


@router.post("/auth/login", response_model=AuthResponse)
async def login(request: LoginRequest, db: Session = Depends(get_db)):
    user = authenticate_user(db, request.username, request.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_access_token(username=user.username, role=user.role)
    return AuthResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=CurrentUserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return CurrentUserResponse(username=current_user.username, role=current_user.role)


@router.get("/sessions/{session_id}", response_model=SessionMessagesResponse)
async def get_session_messages(session_id: str, current_user: User = Depends(get_current_user)):
    messages = [
        MessageInfo(
            type=message["type"],
            content=message["content"],
            timestamp=message["timestamp"],
            rag_trace=message.get("rag_trace"),
        )
        for message in storage.get_session_messages(current_user.username, session_id)
    ]
    metadata = storage.get_session_metadata(current_user.username, session_id)
    return SessionMessagesResponse(
        messages=messages,
        agent_mode=metadata.get("agent_mode", "multi"),
        metadata=metadata,
    )


@router.get("/sessions", response_model=SessionListResponse)
async def list_sessions(current_user: User = Depends(get_current_user)):
    sessions = [SessionInfo(**item) for item in storage.list_session_infos(current_user.username)]
    sessions.sort(key=lambda item: item.updated_at, reverse=True)
    return SessionListResponse(sessions=sessions)


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def delete_session(session_id: str, current_user: User = Depends(get_current_user)):
    deleted = storage.delete_session(current_user.username, session_id)
    legal_decision_orchestrator.reset_session(current_user.username, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionDeleteResponse(session_id=session_id, message="Session deleted")


@router.post("/agent/v2/reset/{session_id}")
async def reset_multi_agent_session(session_id: str, current_user: User = Depends(get_current_user)):
    """重置多智能体会话"""
    legal_decision_orchestrator.reset_session(current_user.username, session_id)
    return {"success": True, "message": f"Session {session_id} reset"}


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    session_id = request.session_id or "default_session"
    agent_mode = request.agent_mode
    _session_metadata(current_user.username, session_id, agent_mode)

    if agent_mode == "single":
        result = chat_with_agent(request.message, user_id=current_user.username, session_id=session_id)
        return ChatResponse(response=result["response"], rag_trace=result.get("rag_trace"))

    result = legal_decision_orchestrator.process(current_user.username, session_id, request.message)
    response = result["response"]
    rag_trace = _build_decision_trace(result)
    _save_multi_turn(
        user_id=current_user.username,
        session_id=session_id,
        user_message=request.message,
        ai_message=response,
        agent_mode=agent_mode,
        rag_trace=rag_trace,
    )
    return ChatResponse(response=response, rag_trace=rag_trace)


@router.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest, current_user: User = Depends(get_current_user)):
    session_id = request.session_id or "default_session"
    agent_mode = request.agent_mode
    _session_metadata(current_user.username, session_id, agent_mode)

    if agent_mode == "single":
        return StreamingResponse(
            chat_with_agent_stream(request.message, user_id=current_user.username, session_id=session_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def event_generator():
        rag_steps: list[dict[str, Any]] = []
        retrieved_docs: list[dict[str, Any]] = []
        final_report: dict[str, Any] = {}
        ai_message = ""
        agent_events: list[dict[str, Any]] = []

        try:
            async for chunk in legal_decision_orchestrator.process_stream(
                current_user.username,
                session_id,
                request.message,
            ):
                if chunk.strip() == "data: [DONE]":
                    continue
                parsed = _parse_orchestrator_chunk(chunk)
                if parsed:
                    agent_events.append(parsed)
                    event_type = parsed.get("type")
                    data = parsed.get("data") or {}

                    if event_type == "final_answer":
                        final_report = data
                        ai_message = parsed.get("content") or data.get("response") or ""
                        retrieved_docs = [
                            {
                                "filename": item.get("title") or "Evidence",
                                "page_number": item.get("page_number") or item.get("graph_path") or "",
                                "text": item.get("content") or "",
                                "score": item.get("confidence"),
                                "source_type": item.get("source_type"),
                                "graph_type": item.get("graph_type"),
                                "node_id": item.get("node_id"),
                                "chunk_id": item.get("chunk_id"),
                                "relation_path": item.get("graph_path"),
                            }
                            for item in data.get("evidence_items", [])
                        ]

                    if event_type in {
                        "plan",
                        "agent_step",
                        "retrieval",
                        "debate_round",
                        "interaction_request",
                        "document_draft",
                        "final_answer",
                    }:
                        icon_map = {
                            "plan": "P",
                            "agent_step": "A",
                            "retrieval": "R",
                            "debate_round": "D",
                            "interaction_request": "Q",
                            "document_draft": "W",
                            "final_answer": "F",
                        }
                        label = parsed.get("agent") or data.get("agent") or event_type.replace("_", " ")
                        detail = (
                            data.get("finding")
                            or data.get("message")
                            or data.get("query")
                            or parsed.get("content")
                            or ""
                        )
                        rag_steps.append(
                            {
                                "icon": icon_map.get(event_type, "S"),
                                "label": label,
                                "detail": detail if isinstance(detail, str) else json.dumps(detail, ensure_ascii=False),
                                "result": data or parsed,
                                "stepKey": event_type,
                            }
                        )
                yield chunk

            rag_trace = {
                "tool_used": True,
                "tool_name": "legal_decision_orchestrator",
                "rag_steps": rag_steps,
                "retrieved_docs": retrieved_docs,
                "task_plan": final_report.get("task_plan", []),
                "agent_events": agent_events,
                "evidence_items": final_report.get("evidence_items", []),
                "debate_summary": final_report.get("debate_summary", {}),
                "pending_interaction": final_report.get("pending_interaction"),
                "document_draft": final_report.get("document_draft", {}),
                "final_report": final_report,
                "run_id": final_report.get("run_id"),
            }
            yield f"data: {json.dumps({'type': 'trace', 'rag_trace': rag_trace}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

            if ai_message:
                _save_multi_turn(
                    user_id=current_user.username,
                    session_id=session_id,
                    user_message=request.message,
                    ai_message=ai_message,
                    agent_mode=agent_mode,
                    rag_trace=rag_trace,
                )
        except Exception as exc:
            error_data = {"type": "error", "content": str(exc)}
            yield f"data: {json.dumps(error_data, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(current_user: User = Depends(get_current_user)):
    files = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    documents = []
    for f in files:
        if f.is_file() and not f.name.startswith("."):
            chunks = parent_chunk_store.get_chunks_by_filename(f.name)
            documents.append(
                DocumentInfo(
                    filename=f.name,
                    file_type=f.suffix.lstrip(".").lower(),
                    chunk_count=len(chunks),
                    uploaded_at=str(f.stat().st_mtime),
                )
            )
    return DocumentListResponse(documents=documents)


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    current_user: User = Depends(require_admin),
):
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / file.filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    chunks = loader.load_document(str(file_path), file_path.name)
    milvus_writer.write(chunks, filename=file_path.name)
    parent_chunk_store.store(chunks)

    return DocumentUploadResponse(
        filename=file_path.name,
        chunks_processed=len(chunks),
        message="Document uploaded and indexed successfully",
    )


PERSONAL_UPLOAD_DIR = DATA_DIR / "personal_documents"

@router.post("/personal/documents/upload", response_model=DocumentUploadResponse)
async def upload_personal_document(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    user_dir = PERSONAL_UPLOAD_DIR / str(current_user.id)
    user_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = user_dir / file.filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    chunks = loader.load_document(str(file_path), file_path.name)
    
    for chunk in chunks:
        chunk["user_id"] = str(current_user.id)
    
    milvus_writer.write(chunks, filename=file_path.name)
    parent_chunk_store.store(chunks)

    return DocumentUploadResponse(
        filename=file_path.name,
        chunks_processed=len(chunks),
        message="Personal document uploaded and indexed successfully",
    )


@router.get("/personal/documents", response_model=DocumentListResponse)
async def list_personal_documents(current_user: User = Depends(get_current_user)):
    user_dir = PERSONAL_UPLOAD_DIR / str(current_user.id)
    documents = []
    
    if user_dir.exists():
        files = sorted(user_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files:
            if f.is_file() and not f.name.startswith("."):
                chunks = parent_chunk_store.get_chunks_by_filename(f.name)
                documents.append(
                    DocumentInfo(
                        filename=f.name,
                        file_type=f.suffix.lstrip(".").lower(),
                        chunk_count=len(chunks),
                        uploaded_at=str(f.stat().st_mtime),
                    )
                )
    
    return DocumentListResponse(documents=documents)


@router.delete("/personal/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_personal_document(filename: str, current_user: User = Depends(get_current_user)):
    user_dir = PERSONAL_UPLOAD_DIR / str(current_user.id)
    file_path = user_dir / filename
    
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    
    file_path.unlink()
    milvus_writer.delete_by_filename(filename, user_id=str(current_user.id))
    
    return DocumentDeleteResponse(
        filename=filename,
        deleted=True,
        message="Personal document deleted successfully",
    )


@router.get("/personal/graph/summary")
async def get_personal_graph_summary(current_user: User = Depends(get_current_user)):
    summary = graph_service.get_graph_summary()
    return summary


@router.get("/personal/graph/search", response_model=GraphSearchResponse)
async def search_personal_graph(
    query: str = Query(..., min_length=1),
    limit: int = Query(10, ge=1, le=50),
    current_user: User = Depends(get_current_user),
):
    results = graph_service.search_graph(query, limit=limit)
    return GraphSearchResponse(query=query, results=results)


@router.delete("/documents/{filename}", response_model=DocumentDeleteResponse)
async def delete_document(filename: str, current_user: User = Depends(require_admin)):
    file_path = UPLOAD_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    milvus_writer.delete_by_filename(filename)
    parent_chunk_store.delete_by_filename(filename)
    file_path.unlink()

    return DocumentDeleteResponse(filename=filename, chunks_deleted=0, message="Document deleted")


@router.get("/graph/overview", response_model=GraphSummaryResponse)
async def graph_overview(current_user: User = Depends(get_current_user)):
    return GraphSummaryResponse(**graph_service.get_overview())


@router.post("/graph/build", response_model=GraphBuildJobResponse)
async def build_graph(
    request: GraphBuildRequest,
    background_tasks: BackgroundTasks,
    _: User = Depends(require_admin),
):
    job = graph_service.create_build_job(
        request.graph_type,
        request.rebuild,
        selected_documents=request.selected_documents if hasattr(request, 'selected_documents') else None,
    )
    background_tasks.add_task(graph_service.run_build_job, job["job_id"])
    return GraphBuildJobResponse(**job)


@router.get("/graph/jobs/{job_id}", response_model=GraphBuildJobResponse)
async def graph_job(job_id: str, _: User = Depends(require_admin)):
    job = graph_service.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Graph build job not found")
    return GraphBuildJobResponse(**job)


@router.delete("/graph/jobs/{job_id}")
async def delete_graph_job(job_id: str, _: User = Depends(require_admin)):
    deleted = graph_service.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Graph build job not found")
    return {"success": True, "message": f"Job {job_id} deleted"}


@router.get("/graph/sources", response_model=GraphBuildSourceResponse)
async def graph_sources(
    graph_type: GraphType,
    current_user: User = Depends(get_current_user),
):
    sources = []
    if graph_type == "law" or graph_type == "all":
        laws_dir = DATA_DIR / "laws"
        if laws_dir.exists():
            for f in sorted(laws_dir.glob("*.txt")):
                sources.append(
                    GraphBuildSourceItem(
                        id=f.name,
                        filename=f.name,
                        graph_type="law",
                        path=str(f),
                    )
                )
    if graph_type == "case" or graph_type == "all":
        cases_dir = DATA_DIR / "cases"
        if cases_dir.exists():
            for f in sorted(cases_dir.glob("*.txt")):
                sources.append(
                    GraphBuildSourceItem(
                        id=f.name,
                        filename=f.name,
                        graph_type="case",
                        path=str(f),
                    )
                )
    return GraphBuildSourceResponse(graph_type=graph_type, total=len(sources), sources=sources)


@router.get("/graph/visualization", response_model=GraphVisualizationResponse)
async def graph_visualization(
    query: str = Query("", description="Search query"),
    node_ids: str = Query("", description="Comma-separated node IDs"),
    limit: int = Query(12, ge=1, le=50),
    hops: int = Query(1, ge=1, le=3),
    current_user: User = Depends(get_current_user),
):
    ids = [i.strip() for i in node_ids.split(",") if i.strip()]
    
    if not ids and not query:
        raise HTTPException(status_code=400, detail="Either query or node_ids is required")
    
    if not ids:
        search_result = graph_service.search(query, limit=limit)
        ids = [item["id"] for item in search_result.get("results", [])]
    
    subgraph = graph_service.store.get_subgraph(ids, hops=hops)
    nodes = [
        GraphNode(
            id=n["n"]["id"],
            label=n["n"].get("title") or n["n"].get("case_title") or n["n"].get("name") or n["n"].get("id"),
            type=(n["labels"] or ["Node"])[0],
            properties=dict(n["n"]),
        )
        for n in subgraph.get("nodes", [])
    ]
    edges = [
        GraphEdge(
            id=f"{e['source']['id']}-{e['rel_type']}-{e['target']['id']}",
            source=e["source"]["id"],
            target=e["target"]["id"],
            label=e["rel_type"],
            type=e["rel_type"],
            properties=e.get("rel_props", {}),
        )
        for e in subgraph.get("edges", [])
    ]
    return GraphVisualizationResponse(nodes=nodes, edges=edges, summary={})


@router.get("/graph/search", response_model=GraphSearchResponse)
async def graph_search(
    query: str = Query(..., min_length=1),
    limit: int = Query(12, ge=1, le=100),
    current_user: User = Depends(get_current_user),
):
    result = graph_service.search(query, limit=limit)
    return GraphSearchResponse(
        query=result["query"],
        results=[GraphSearchItem(**r) for r in result["results"]],
        summary=result["summary"],
    )


@router.post("/decision/runs/{run_id}/resume", response_model=DecisionRunResponse)
async def resume_decision_run(
    run_id: str,
    request: DecisionRunResumeRequest,
    current_user: User = Depends(get_current_user),
):
    result = legal_decision_orchestrator.resume_run(
        current_user.username,
        run_id,
        {"message": request.message, "fields": request.fields},
    )
    return DecisionRunResponse(**result)


@router.get("/decision/runs/{run_id}", response_model=DecisionRunResponse)
async def get_decision_run(run_id: str, current_user: User = Depends(get_current_user)):
    result = legal_decision_orchestrator.get_run(current_user.username, run_id)
    if not result:
        raise HTTPException(status_code=404, detail="Decision run not found")
    return DecisionRunResponse(**result)


@router.get("/admin/users", response_model=UserListResponse)
async def list_users(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    total = db.query(User).count()
    users = db.query(User).order_by(User.created_at.desc()).offset(skip).limit(limit).all()
    return UserListResponse(
        users=[
            UserResponse(
                id=u.id,
                username=u.username,
                role=u.role,
                created_at=u.created_at.isoformat() if u.created_at else None,
            )
            for u in users
        ],
        total=total,
    )


@router.get("/admin/users/{username}/sessions", response_model=UserSessionsResponse)
async def get_user_sessions(
    username: str,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    sessions = db.query(ChatSession).filter(ChatSession.user_id == user.id).order_by(ChatSession.updated_at.desc()).all()
    session_details = []
    for s in sessions:
        msg_count = db.query(ChatMessage).filter(ChatMessage.session_ref_id == s.id).count()
        metadata = s.metadata_json or {}
        session_details.append(
            SessionDetailResponse(
                session_id=s.session_id,
                agent_mode=metadata.get("agent_mode"),
                message_count=msg_count,
                created_at=s.created_at.isoformat() if s.created_at else None,
                updated_at=s.updated_at.isoformat() if s.updated_at else None,
            )
        )
    return UserSessionsResponse(username=username, sessions=session_details, total=len(session_details))


@router.put("/admin/users/{username}", response_model=UserResponse)
async def update_user(
    username: str,
    request: UserUpdateRequest,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if request.role in ("user", "admin"):
        user.role = request.role
    if request.password:
        user.password_hash = get_password_hash(request.password)

    db.commit()
    db.refresh(user)
    return UserResponse(
        id=user.id,
        username=user.username,
        role=user.role,
        created_at=user.created_at.isoformat() if user.created_at else None,
    )


@router.delete("/admin/users/{username}")
async def delete_user(
    username: str,
    current_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    if username == current_user.username:
        raise HTTPException(status_code=400, detail="Cannot delete yourself")

    user = db.query(User).filter(User.username == username).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    db.delete(user)
    db.commit()
    return {"success": True, "message": f"User {username} deleted"}


@router.delete("/admin/sessions/{session_id}")
async def delete_user_session(
    session_id: str,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    session = db.query(ChatSession).filter(ChatSession.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    db.delete(session)
    db.commit()
    return {"success": True, "message": f"Session {session_id} deleted"}
