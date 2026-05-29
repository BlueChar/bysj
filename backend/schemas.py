from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


AgentMode = Literal["single", "multi"]
GraphType = Literal["law", "case", "all"]


class RegisterRequest(BaseModel):
    username: str
    password: str
    role: Optional[str] = "user"
    admin_code: Optional[str] = None


class LoginRequest(BaseModel):
    username: str
    password: str


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class CurrentUserResponse(BaseModel):
    username: str
    role: str


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_session"
    agent_mode: AgentMode = "multi"

    @field_validator("agent_mode", mode="before")
    @classmethod
    def normalize_agent_mode(cls, value: Any) -> AgentMode:
        if isinstance(value, bool) or value is None:
            return "multi"
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"single", "multi"}:
                return normalized
        return "multi"


class RetrievedChunk(BaseModel):
    filename: str
    page_number: Optional[str | int] = None
    text: Optional[str] = None
    score: Optional[float] = None
    rrf_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    source_type: Optional[str] = None
    graph_type: Optional[str] = None
    node_id: Optional[str] = None
    path_score: Optional[float] = None
    relation_path: Optional[str] = None


class RagTrace(BaseModel):
    tool_used: bool
    tool_name: str
    query: Optional[str] = None
    expanded_query: Optional[str] = None
    step_back_question: Optional[str] = None
    step_back_answer: Optional[str] = None
    expansion_type: Optional[str] = None
    hypothetical_doc: Optional[str] = None
    retrieval_stage: Optional[str] = None
    grade_score: Optional[str] = None
    grade_route: Optional[str] = None
    rewrite_needed: Optional[bool] = None
    rewrite_strategy: Optional[str] = None
    rewrite_query: Optional[str] = None
    rerank_enabled: Optional[bool] = None
    rerank_applied: Optional[bool] = None
    rerank_model: Optional[str] = None
    rerank_endpoint: Optional[str] = None
    rerank_error: Optional[str] = None
    retrieval_mode: Optional[str] = None
    candidate_k: Optional[int] = None
    leaf_retrieve_level: Optional[int] = None
    auto_merge_enabled: Optional[bool] = None
    auto_merge_applied: Optional[bool] = None
    auto_merge_threshold: Optional[int] = None
    auto_merge_replaced_chunks: Optional[int] = None
    auto_merge_steps: Optional[int] = None
    graph_enabled: Optional[bool] = None
    graph_applied: Optional[bool] = None
    graph_hits: Optional[int] = None
    graph_query: Optional[str] = None
    graph_relation_paths: Optional[list[str]] = None
    rag_steps: Optional[list[dict[str, Any]]] = None
    retrieved_docs: Optional[list[dict[str, Any]]] = None
    task_plan: Optional[list[dict[str, Any]]] = None
    agent_events: Optional[list[dict[str, Any]]] = None
    evidence_items: Optional[list[dict[str, Any]]] = None
    debate_summary: Optional[dict[str, Any]] = None
    pending_interaction: Optional[dict[str, Any]] = None
    document_draft: Optional[dict[str, Any]] = None
    final_report: Optional[dict[str, Any]] = None
    run_id: Optional[str] = None
    retrieved_chunks: Optional[list[RetrievedChunk]] = None
    initial_retrieved_chunks: Optional[list[RetrievedChunk]] = None
    expanded_retrieved_chunks: Optional[list[RetrievedChunk]] = None


class ChatResponse(BaseModel):
    response: str
    rag_trace: Optional[RagTrace] = None


class MessageInfo(BaseModel):
    type: str
    content: str
    timestamp: str
    rag_trace: Optional[RagTrace] = None


class SessionMessagesResponse(BaseModel):
    messages: list[MessageInfo]
    agent_mode: AgentMode = "multi"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionInfo(BaseModel):
    session_id: str
    updated_at: str
    message_count: int
    agent_mode: AgentMode = "multi"
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionListResponse(BaseModel):
    sessions: list[SessionInfo]


class SessionDeleteResponse(BaseModel):
    session_id: str
    message: str


class DocumentInfo(BaseModel):
    filename: str
    file_type: str
    chunk_count: int
    uploaded_at: Optional[str] = None


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_processed: int
    message: str


class DocumentDeleteResponse(BaseModel):
    filename: str
    chunks_deleted: int
    message: str


class GraphBuildRequest(BaseModel):
    graph_type: GraphType
    rebuild: bool = False
    selected_documents: list[str] = Field(default_factory=list)


class GraphBuildJobResponse(BaseModel):
    job_id: str
    graph_type: GraphType
    status: str
    rebuild: bool
    processed_count: int = 0
    success_count: int = 0
    error_count: int = 0
    message: str = ""
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    selected_documents: list[str] = Field(default_factory=list)


class GraphBuildSourceItem(BaseModel):
    id: str
    filename: str
    graph_type: Literal["law", "case"]
    path: str


class GraphBuildSourceResponse(BaseModel):
    graph_type: GraphType
    total: int
    sources: list[GraphBuildSourceItem] = Field(default_factory=list)


class GraphSummaryResponse(BaseModel):
    available: bool
    node_count: int = 0
    edge_count: int = 0
    law_count: int = 0
    article_count: int = 0
    case_count: int = 0
    authority_count: int = 0
    concept_count: int = 0
    last_jobs: list[GraphBuildJobResponse] = Field(default_factory=list)
    message: str = ""


class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    label: str
    type: str
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphVisualizationResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class GraphSearchItem(BaseModel):
    id: str
    label: str
    type: str
    summary: str = ""
    score: float = 0.0
    properties: dict[str, Any] = Field(default_factory=dict)


class GraphSearchResponse(BaseModel):
    query: str
    results: list[GraphSearchItem] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class DecisionRunResumeRequest(BaseModel):
    message: Optional[str] = ""
    fields: dict[str, Any] = Field(default_factory=dict)


class DecisionRunEventResponse(BaseModel):
    id: int
    run_id: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class DecisionRunResponse(BaseModel):
    run_id: str
    user_id: str
    session_id: str
    status: str
    phase: str
    intent: str
    case_profile: dict[str, Any] = Field(default_factory=dict)
    task_plan: list[dict[str, Any]] = Field(default_factory=list)
    agent_outputs: dict[str, Any] = Field(default_factory=dict)
    pending_interaction: Optional[dict[str, Any]] = None
    evidence_bundle: list[dict[str, Any]] = Field(default_factory=list)
    final_result: dict[str, Any] = Field(default_factory=dict)
    events: list[DecisionRunEventResponse] = Field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class UserResponse(BaseModel):
    id: int
    username: str
    role: str
    created_at: Optional[str] = None


class UserListResponse(BaseModel):
    users: list[UserResponse]
    total: int


class UserUpdateRequest(BaseModel):
    role: Optional[str] = None
    password: Optional[str] = None


class SessionDetailResponse(BaseModel):
    session_id: str
    agent_mode: Optional[str] = None
    message_count: int
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class UserSessionsResponse(BaseModel):
    username: str
    sessions: list[SessionDetailResponse]
    total: int
