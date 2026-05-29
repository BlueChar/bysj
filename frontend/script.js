const { createApp } = Vue;

const FINAL_JOB_STATUSES = new Set(["completed", "completed_with_errors", "failed"]);

function createSessionId() {
    return `session_${Date.now()}`;
}

function createEmptyGraphOverview() {
    return {
        available: false,
        node_count: 0,
        edge_count: 0,
        law_count: 0,
        article_count: 0,
        case_count: 0,
        authority_count: 0,
        concept_count: 0,
        last_jobs: [],
        message: ""
    };
}

function compactText(value) {
    return String(value || "").replace(/\s+/g, " ").trim();
}

createApp({
    data() {
        return {
            messages: [],
            userInput: "",
            isLoading: false,
            activeNav: "newChat",
            abortController: null,
            sessionId: createSessionId(),
            sessions: [],
            showHistorySidebar: false,
            isComposing: false,
            token: localStorage.getItem("accessToken") || "",
            currentUser: null,
            authMode: "login",
            authForm: {
                username: "",
                password: "",
                role: "user",
                admin_code: ""
            },
            authLoading: false,
            agentMode: "single", // localStorage.getItem("agentMode") || "multi",

            documents: [],
            documentsLoading: false,
            selectedFile: null,
            isUploading: false,
            uploadProgress: "",

            settingsTab: "documents",
            graphOverview: createEmptyGraphOverview(),
            graphRebuild: false,
            graphBuildLoading: "",
            graphActiveJob: null,
            graphPollingTimer: null,
            graphSources: [],
            graphSelectedFiles: [],
            graphSelectFiles: false,
            graphSearchQuery: "",
            graphSearchResults: [],
            graphVisualization: {
                nodes: [],
                edges: [],
                summary: {}
            },
            graphLoadingSearch: false,
            graphLoadingVisualization: false,
            graphHops: 1,
            selectedGraphNode: null,
            pendingGraphNodeId: null,
            graphCy: null,

            showCorrectModal: false,
            currentCorrectStep: null,
            currentMessageIndex: null,
            correctedData: "",
            isCorrecting: false,

            adminUsers: [],
            usersLoading: false,
            selectedUserSessions: null,
            selectedUserUsername: null,

            personalDocuments: [],
            personalLoading: false,
            personalUploading: false,
            personalGraphStats: { nodes: 0, edges: 0 },
            personalGraphQuery: "",
            personalGraphResults: []
        };
    },
    computed: {
        isAuthenticated() {
            return Boolean(this.token && this.currentUser);
        },
        isAdmin() {
            return this.currentUser?.role === "admin";
        },
        visibleGraphJobs() {
            const merged = [];
            const seen = new Set();
            const candidates = this.graphActiveJob
                ? [this.graphActiveJob, ...(this.graphOverview.last_jobs || [])]
                : (this.graphOverview.last_jobs || []);

            for (const job of candidates) {
                if (!job || seen.has(job.job_id)) {
                    continue;
                }
                seen.add(job.job_id);
                merged.push(job);
            }
            return merged.slice(0, 6);
        }
    },
    async mounted() {
        this.configureMarked();
        if (this.token) {
            try {
                await this.fetchMe();
            } catch (_) {
                this.handleLogout();
            }
        }
    },
    beforeUnmount() {
        this.stopGraphPolling();
        this.destroyGraph();
    },
    methods: {
        configureMarked() {
            marked.setOptions({
                gfm: true,
                breaks: true,
                highlight(code, lang) {
                    const language = hljs.getLanguage(lang) ? lang : "plaintext";
                    return hljs.highlight(code, { language }).value;
                }
            });
        },

        parseMarkdown(text) {
            return marked.parse(text || "");
        },

        escapeHtml(text) {
            const div = document.createElement("div");
            div.textContent = text || "";
            return div.innerHTML;
        },

        authHeaders(extra = {}) {
            const headers = { ...extra };
            if (this.token) {
                headers.Authorization = `Bearer ${this.token}`;
            }
            return headers;
        },

        async authFetch(url, options = {}) {
            const opts = { ...options };
            opts.headers = this.authHeaders(opts.headers || {});
            const response = await fetch(url, opts);
            if (response.status === 401) {
                this.handleLogout();
                throw new Error("登录已失效，请重新登录");
            }
            return response;
        },

        setAgentMode(mode) {
            this.agentMode = mode === "single" ? "single" : "multi";
            localStorage.setItem("agentMode", this.agentMode);
        },

        resetComposerState() {
            this.userInput = "";
            this.resetTextareaHeight();
        },

        resetGraphState() {
            this.graphOverview = createEmptyGraphOverview();
            this.graphBuildLoading = "";
            this.graphActiveJob = null;
            this.graphSearchQuery = "";
            this.graphSearchResults = [];
            this.graphVisualization = { nodes: [], edges: [], summary: {} };
            this.selectedGraphNode = null;
            this.pendingGraphNodeId = null;
            this.stopGraphPolling();
            this.destroyGraph();
        },

        createBotPlaceholder() {
            return {
                text: "",
                isUser: false,
                isThinking: true,
                ragTrace: null,
                ragSteps: [],
                showThinking: true,
                retrievedDocs: [],
                showRetrievedDocs: false,
                pendingInteraction: null,
                documentDraft: "",
                agentMode: this.agentMode
            };
        },

        normalizeRetrievedDocs(docs = []) {
            return (docs || []).map((doc, index) => ({
                ...doc,
                _id: doc.node_id || `${doc.filename || "doc"}_${doc.page_number || ""}_${index}`,
                filename: doc.filename || "未知来源",
                text: compactText(doc.text || "")
            }));
        },

        inferStepKey(step) {
            const hint = `${step?.stepKey || ""} ${step?.label || ""}`.toLowerCase();
            if (hint.includes("case_analysis") || hint.includes("案件分析")) return "case_analysis";
            if (hint.includes("law_retrieval") || hint.includes("法条检索") || hint.includes("法规检索")) return "law_retrieval";
            if (hint.includes("case_comparison") || hint.includes("类案比对")) return "case_comparison";
            if (hint.includes("penalty_calculation") || hint.includes("处罚计算")) return "penalty_calculation";
            if (hint.includes("plan") || hint.includes("任务规划")) return "plan";
            if (hint.includes("agent_step") || hint.includes("专业智能体")) return "agent_step";
            if (hint.includes("retrieval") || hint.includes("证据检索")) return "retrieval";
            if (hint.includes("debate_round") || hint.includes("辩论")) return "debate_round";
            if (hint.includes("interaction_request") || hint.includes("补充信息")) return "interaction_request";
            if (hint.includes("document_draft") || hint.includes("文书草案")) return "document_draft";
            return "";
        },

        normalizeRagSteps(steps = []) {
            return (steps || []).map((step) => ({
                icon: step.icon || "•",
                label: step.label || "处理中",
                detail: typeof step.detail === "string"
                    ? step.detail
                    : (step.detail !== undefined && step.detail !== null
                        ? this.safeStringify(step.detail)
                        : ""),
                result: step.result ?? null,
                stepKey: step.stepKey || this.inferStepKey(step)
            }));
        },

        normalizeMessage(msg, sessionAgentMode = "multi") {
            const ragTrace = msg.rag_trace || null;
            const retrievedDocs = this.normalizeRetrievedDocs(
                ragTrace?.retrieved_docs || ragTrace?.retrieved_chunks || []
            );
            return {
                text: msg.content || "",
                isUser: msg.type === "human",
                isThinking: false,
                ragTrace,
                ragSteps: this.normalizeRagSteps(ragTrace?.rag_steps || []),
                showThinking: false,
                retrievedDocs,
                showRetrievedDocs: false,
                pendingInteraction: ragTrace?.pending_interaction || null,
                documentDraft: ragTrace?.document_draft?.draft_markdown || "",
                agentMode: sessionAgentMode
            };
        },

        safeStringify(value) {
            try {
                const text = JSON.stringify(value, null, 2);
                return text.length > 600 ? `${text.slice(0, 600)}...` : text;
            } catch (_) {
                return String(value);
            }
        },

        formatEventResult(value) {
            if (value === null || value === undefined) return "";
            if (typeof value === "string") return value;
            return this.safeStringify(value);
        },

        shouldShowThinking(msg) {
            return !msg.isUser && (msg.isThinking || (msg.ragSteps && msg.ragSteps.length));
        },

        canCorrectStep(step) {
            return Boolean(step && step.result && this.inferStepKey(step));
        },

        sourceTypeLabel(doc) {
            if (doc?.source_type === "graph") {
                return doc.graph_type === "case" ? "图谱 · 案例" : "图谱 · 法规";
            }
            return "向量 RAG";
        },

        traceSourceChunks(trace) {
            const initial = trace?.initial_retrieved_chunks || [];
            const expanded = trace?.expanded_retrieved_chunks || [];
            const merged = trace?.retrieved_chunks || [];
            if (initial.length || expanded.length) {
                return [...initial, ...expanded];
            }
            return merged;
        },

        graphTypeLabel(graphType) {
            if (graphType === "law") return "法规图谱";
            if (graphType === "case") return "案例图谱";
            if (graphType === "all") return "全部图谱";
            return graphType || "未知类型";
        },

        graphNodeTypeLabel(nodeType) {
            const labelMap = {
                Law: "法规",
                LawArticle: "法条",
                Case: "案例",
                Authority: "执法机关",
                LegalConcept: "法律概念",
                ProcedureConcept: "程序概念",
                PenaltyType: "处罚类型",
                Party: "当事人",
                PenaltyDecision: "处罚决定"
            };
            return labelMap[nodeType] || nodeType || "节点";
        },

        buildStatusLabel(status) {
            const map = {
                pending: "排队中",
                running: "运行中",
                completed: "已完成",
                completed_with_errors: "完成但有错误",
                failed: "失败"
            };
            return map[status] || status || "未知";
        },

        buildStatusClass(status) {
            if (status === "completed") return "success";
            if (status === "completed_with_errors") return "warning";
            if (status === "failed") return "danger";
            if (status === "running") return "info";
            return "muted";
        },

        getFileIcon(fileType) {
            if (fileType === "PDF") return "fas fa-file-pdf";
            if (fileType === "Word") return "fas fa-file-word";
            if (fileType === "Excel") return "fas fa-file-excel";
            if (fileType === "Text") return "fas fa-file-lines";
            return "fas fa-file";
        },

        formatGraphValue(value) {
            if (value === null || value === undefined || value === "") {
                return "—";
            }
            if (Array.isArray(value)) {
                return value.map((item) => this.formatGraphValue(item)).join("、");
            }
            if (typeof value === "object") {
                const text = this.safeStringify(value);
                return text.length > 200 ? `${text.slice(0, 200)}...` : text;
            }
            const text = String(value);
            return text.length > 200 ? `${text.slice(0, 200)}...` : text;
        },

        summarizeGraphProperties(properties = {}) {
            const preferredKeys = [
                "summary",
                "fact_excerpt",
                "source_excerpt",
                "text",
                "content",
                "description"
            ];
            for (const key of preferredKeys) {
                const value = compactText(properties[key]);
                if (value) {
                    return value.length > 260 ? `${value.slice(0, 260)}...` : value;
                }
            }
            const values = Object.values(properties)
                .map((item) => compactText(typeof item === "string" ? item : ""))
                .filter(Boolean);
            if (!values.length) {
                return "暂无摘要";
            }
            const merged = values.join("；");
            return merged.length > 260 ? `${merged.slice(0, 260)}...` : merged;
        },

        parseSseData(block) {
            const lines = block
                .split("\n")
                .filter((line) => line.startsWith("data:"))
                .map((line) => line.slice(5).trimStart());
            return lines.join("\n");
        },

        pushStepToMessage(message, step) {
            if (!message.ragSteps) {
                message.ragSteps = [];
            }
            message.ragSteps.push(this.normalizeRagSteps([step])[0]);
        },

        formatFinalReport(report = {}) {
            const lines = ["# 案件分析报告", ""];

            const caseSummary = report.case_summary || {};
            if (Object.keys(caseSummary).length) {
                lines.push("## 一、案件摘要");
                lines.push(`- 案件类型：${caseSummary.case_type || "待确认"}`);
                lines.push(`- 发生时间：${caseSummary.occurrence_time || "待确认"}`);
                lines.push(`- 发生地点：${caseSummary.location || "待确认"}`);
                lines.push(`- 主体：${caseSummary.subject || "待确认"}`);
                lines.push(`- 对象：${caseSummary.object || "待确认"}`);
                lines.push(`- 严重程度：${caseSummary.severity || "待确认"}`);
                lines.push(`- 危害后果：${caseSummary.harm_consequences || "待确认"}`);
                lines.push(`- 主观状态：${caseSummary.subjective_state || "待确认"}`);
                lines.push("");
            }

            const legalBasis = report.legal_basis || {};
            if (Object.keys(legalBasis).length) {
                lines.push("## 二、法律依据");
                const relevantLaws = legalBasis.relevant_laws || [];
                relevantLaws.forEach((law, index) => {
                    lines.push(`${index + 1}. **${law.law_name || "未知法规"} ${law.article || ""}**`);
                    if (law.content) lines.push(`   ${law.content}`);
                    if (law.applicability) lines.push(`   适用性：${law.applicability}`);
                    if (law.match_reason) lines.push(`   匹配理由：${law.match_reason}`);
                });
                if (legalBasis.penalty_standards) {
                    lines.push(`- 处罚标准：${legalBasis.penalty_standards}`);
                }
                lines.push("");
            }

            const caseReferences = report.case_references || {};
            if (Object.keys(caseReferences).length) {
                lines.push("## 三、类案参考");
                const similarCases = caseReferences.similar_cases || [];
                similarCases.forEach((item, index) => {
                    lines.push(`${index + 1}. **${item.case_name || "未知案例"}** (${item.case_id || "无案号"})`);
                    if (item.facts) lines.push(`   案情：${item.facts}`);
                    if (item.verdict) lines.push(`   结果：${item.verdict}`);
                    if (item.key_points) lines.push(`   要点：${item.key_points}`);
                });
                if (caseReferences.comparison_analysis) {
                    lines.push(`- 比对分析：${caseReferences.comparison_analysis}`);
                }
                lines.push("");
            }

            const penalty = report.penalty_suggestion || {};
            if (Object.keys(penalty).length) {
                lines.push("## 四、处罚建议");
                lines.push(`- 建议处罚：${penalty.suggested_penalty || "待确认"}`);
                lines.push(`- 处罚幅度：${penalty.penalty_range || "待确认"}`);
                lines.push(`- 计算依据：${penalty.calculation_basis || "待确认"}`);
                const considerations = penalty.considerations || [];
                if (considerations.length) {
                    lines.push("- 考量因素：");
                    considerations.forEach((item) => lines.push(`  - ${item}`));
                }
                const alternatives = penalty.alternative_options || [];
                if (alternatives.length) {
                    lines.push("- 备选方案：");
                    alternatives.forEach((item) => lines.push(`  - ${item.option || "方案"}：${item.reason || ""}`));
                }
                lines.push("");
            }

            return lines.join("\n").trim();
        },

        async fetchMe() {
            const response = await this.authFetch("/auth/me");
            if (!response.ok) {
                throw new Error("认证失败");
            }
            this.currentUser = await response.json();
        },

        async handleAuthSubmit() {
            if (this.authLoading) return;

            const username = this.authForm.username.trim();
            const password = this.authForm.password.trim();
            if (!username || !password) {
                alert("用户名和密码不能为空");
                return;
            }

            this.authLoading = true;
            try {
                const endpoint = this.authMode === "login" ? "/auth/login" : "/auth/register";
                const payload = { username, password };
                if (this.authMode === "register") {
                    payload.role = this.authForm.role;
                    payload.admin_code = this.authForm.admin_code || null;
                }

                const response = await fetch(endpoint, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload)
                });

                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "认证失败");
                }

                this.token = data.access_token;
                localStorage.setItem("accessToken", this.token);
                this.currentUser = { username: data.username, role: data.role };
                this.messages = [];
                this.sessionId = createSessionId();
                this.activeNav = "newChat";
                this.showHistorySidebar = false;
                this.authForm.password = "";
                this.authForm.admin_code = "";
                this.resetGraphState();
            } catch (error) {
                alert(error.message);
            } finally {
                this.authLoading = false;
            }
        },

        handleLogout() {
            this.token = "";
            localStorage.removeItem("accessToken");
            this.currentUser = null;
            this.messages = [];
            this.sessions = [];
            this.documents = [];
            this.selectedFile = null;
            this.uploadProgress = "";
            this.activeNav = "newChat";
            this.showHistorySidebar = false;
            this.sessionId = createSessionId();
            this.stopGraphPolling();
            this.destroyGraph();
            this.resetGraphState();
        },

        handleCompositionStart() {
            this.isComposing = true;
        },

        handleCompositionEnd() {
            this.isComposing = false;
        },

        handleKeyDown(event) {
            if (event.key === "Enter" && !event.shiftKey && !this.isComposing) {
                event.preventDefault();
                this.handleSend();
            }
        },

        handleStop() {
            if (this.abortController) {
                this.abortController.abort();
            }
        },

        async handleSend() {
            if (!this.isAuthenticated) {
                alert("请先登录");
                return;
            }

            const text = this.userInput.trim();
            if (!text || this.isLoading || this.isComposing) {
                return;
            }

            this.messages.push({
                text,
                isUser: true,
                agentMode: this.agentMode
            });

            this.resetComposerState();
            this.$nextTick(() => this.scrollToBottom());

            this.isLoading = true;
            const botMessage = this.createBotPlaceholder();
            this.messages.push(botMessage);
            const botIndex = this.messages.length - 1;
            this.abortController = new AbortController();

            try {
                const response = await this.authFetch("/chat/stream", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        message: text,
                        session_id: this.sessionId,
                        agent_mode: this.agentMode
                    }),
                    signal: this.abortController.signal
                });

                if (!response.ok) {
                    const payload = await response.json().catch(() => ({}));
                    throw new Error(payload.detail || `HTTP ${response.status}`);
                }
                if (!response.body) {
                    throw new Error("服务端未返回流式响应");
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let buffer = "";

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) {
                        break;
                    }

                    buffer += decoder.decode(value, { stream: true });
                    let boundary = buffer.indexOf("\n\n");
                    while (boundary !== -1) {
                        const block = buffer.slice(0, boundary);
                        buffer = buffer.slice(boundary + 2);
                        boundary = buffer.indexOf("\n\n");

                        const payload = this.parseSseData(block);
                        if (!payload || payload === "[DONE]") {
                            continue;
                        }

                        let data;
                        try {
                            data = JSON.parse(payload);
                        } catch (error) {
                            console.warn("SSE parse error:", error, payload);
                            continue;
                        }

                        const target = this.messages[botIndex];
                        if (!target) {
                            continue;
                        }

                        if (data.type === "content") {
                            target.isThinking = false;
                            target.text += data.content || "";
                        } else if (data.type === "trace") {
                            target.ragTrace = data.rag_trace || null;
                            if ((!target.ragSteps || !target.ragSteps.length) && data.rag_trace?.rag_steps?.length) {
                                target.ragSteps = this.normalizeRagSteps(data.rag_trace.rag_steps);
                            }
                            if ((!target.retrievedDocs || !target.retrievedDocs.length)) {
                                target.retrievedDocs = this.normalizeRetrievedDocs(
                                    data.rag_trace?.retrieved_docs || data.rag_trace?.retrieved_chunks || []
                                );
                            }
                            target.pendingInteraction = data.rag_trace?.pending_interaction || target.pendingInteraction || null;
                            target.documentDraft = data.rag_trace?.document_draft?.draft_markdown || target.documentDraft || "";
                        } else if (data.type === "rag_step") {
                            this.pushStepToMessage(target, data.step || {});
                        } else if (data.type === "plan") {
                            this.pushStepToMessage(target, {
                                icon: "P",
                                label: "任务规划",
                                detail: (data.plan || []).map(step => step.goal || step.id || step.agent).filter(Boolean).join(" → "),
                                result: data.plan || [],
                                stepKey: "plan"
                            });
                        } else if (data.type === "agent_step") {
                            const payload = data.data || {};
                            this.pushStepToMessage(target, {
                                icon: "A",
                                label: data.agent || payload.agent || "专业智能体",
                                detail: payload.finding || this.formatEventResult(payload),
                                result: payload,
                                stepKey: "agent_step"
                            });
                        } else if (data.type === "retrieval") {
                            const payload = data.data || {};
                            this.pushStepToMessage(target, {
                                icon: "R",
                                label: data.agent || "证据检索",
                                detail: `${payload.query || "检索查询"}｜命中 ${(payload.items || []).length} 条`,
                                result: payload,
                                stepKey: "retrieval"
                            });
                            if (payload.items?.length) {
                                const docs = payload.items.map(item => ({
                                    filename: item.title,
                                    text: item.content,
                                    page_number: item.page_number || item.graph_path,
                                    source_type: item.source_type,
                                    graph_type: item.graph_type,
                                    node_id: item.node_id,
                                    chunk_id: item.chunk_id,
                                    relation_path: item.graph_path,
                                    score: item.confidence
                                }));
                                target.retrievedDocs = this.normalizeRetrievedDocs([
                                    ...(target.retrievedDocs || []),
                                    ...docs
                                ]);
                            }
                        } else if (data.type === "debate_round") {
                            const payload = data.data || {};
                            this.pushStepToMessage(target, {
                                icon: "D",
                                label: "专业智能体辩论",
                                detail: payload.summary || this.formatEventResult(payload),
                                result: payload,
                                stepKey: "debate_round"
                            });
                        } else if (data.type === "interaction_request") {
                            const payload = data.data || {};
                            target.pendingInteraction = payload;
                            this.pushStepToMessage(target, {
                                icon: "Q",
                                label: "需要补充信息",
                                detail: payload.message || "",
                                result: payload,
                                stepKey: "interaction_request"
                            });
                        } else if (data.type === "document_draft") {
                            target.documentDraft = data.data?.draft_markdown || "";
                            this.pushStepToMessage(target, {
                                icon: "W",
                                label: "处罚文书草案",
                                detail: data.data?.status || "已生成草案",
                                result: data.data || {},
                                stepKey: "document_draft"
                            });
                        } else if (data.type === "final_answer") {
                            target.isThinking = false;
                            target.text = data.content || data.data?.response || "";
                            target.pendingInteraction = data.data?.pending_interaction || target.pendingInteraction || null;
                            target.documentDraft = data.data?.document_draft?.draft_markdown || target.documentDraft || "";
                        } else if (data.type === "status") {
                            this.pushStepToMessage(target, {
                                icon: "S",
                                label: data.content || "处理中",
                                detail: "",
                                stepKey: "status"
                            });
                        } else if (data.type === "case_analysis") {
                            this.pushStepToMessage(target, {
                                icon: "A",
                                label: "案件分析完成",
                                detail: this.formatEventResult(data.data),
                                result: data.data,
                                stepKey: "case_analysis"
                            });
                        } else if (data.type === "law_retrieval") {
                            this.pushStepToMessage(target, {
                                icon: "L",
                                label: "法规检索完成",
                                detail: this.formatEventResult(data.data),
                                result: data.data,
                                stepKey: "law_retrieval"
                            });
                        } else if (data.type === "case_comparison") {
                            this.pushStepToMessage(target, {
                                icon: "C",
                                label: "类案比对完成",
                                detail: this.formatEventResult(data.data),
                                result: data.data,
                                stepKey: "case_comparison"
                            });
                        } else if (data.type === "penalty_calculation") {
                            this.pushStepToMessage(target, {
                                icon: "P",
                                label: "处罚计算完成",
                                detail: this.formatEventResult(data.data),
                                result: data.data,
                                stepKey: "penalty_calculation"
                            });
                        } else if (data.type === "final_report") {
                            target.isThinking = false;
                            target.text = this.formatFinalReport(data.data || {});
                        } else if (data.type === "retrieved_docs") {
                            const docs = data.data || [];
                            // 在控制台显示 rerank 信息
                            console.log("🔍 检索结果与 Rerank 信息：");
                            console.log(`文档数量: ${docs.length}`);
                            
                            // 检查是否有 rerank 信息
                            const hasRerank = docs.some(doc => doc.rerank_score !== undefined);
                            if (hasRerank) {
                                console.log("✅ 已使用 Rerank");
                                docs.forEach((doc, index) => {
                                    if (doc.rerank_score) {
                                        console.log(`  ${index + 1}. ${doc.filename || '未知文件'} - Rerank 得分: ${(doc.rerank_score * 100).toFixed(1)}%`);
                                    }
                                });
                            } else {
                                console.log("ℹ️ 未使用 Rerank");
                            }
                            
                            target.retrievedDocs = this.normalizeRetrievedDocs(docs);
                        } else if (data.type === "error") {
                            target.isThinking = false;
                            target.text = target.text
                                ? `${target.text}\n\n[错误] ${data.content || "未知错误"}`
                                : `抱歉，处理过程中出现问题：${data.content || "未知错误"}`;
                        }
                    }

                    this.$nextTick(() => this.scrollToBottom());
                }
            } catch (error) {
                const target = this.messages[botIndex];
                if (error.name === "AbortError") {
                    target.isThinking = false;
                    target.text = target.text || "回答已停止。";
                } else {
                    target.isThinking = false;
                    target.text = `抱歉，系统出现问题：${error.message}`;
                }
            } finally {
                this.isLoading = false;
                this.abortController = null;
                this.$nextTick(() => this.scrollToBottom());
            }
        },

        autoResize(event) {
            const textarea = event.target;
            textarea.style.height = "auto";
            textarea.style.height = `${textarea.scrollHeight}px`;
        },

        resetTextareaHeight() {
            if (this.$refs.textarea) {
                this.$refs.textarea.style.height = "auto";
            }
        },

        scrollToBottom() {
            if (this.$refs.chatContainer) {
                this.$refs.chatContainer.scrollTop = this.$refs.chatContainer.scrollHeight;
            }
        },

        handleNewChat() {
            if (!this.isAuthenticated) return;
            this.messages = [];
            this.sessionId = createSessionId();
            this.activeNav = "newChat";
            this.showHistorySidebar = false;
        },

        handleClearChat() {
            if (!this.isAuthenticated) return;
            if (confirm("确定要清空当前对话吗？")) {
                this.messages = [];
            }
        },

        async handleHistory() {
            if (!this.isAuthenticated) return;
            this.activeNav = "history";
            this.showHistorySidebar = true;

            try {
                const response = await this.authFetch("/sessions");
                if (!response.ok) {
                    throw new Error("加载历史会话失败");
                }
                const data = await response.json();
                this.sessions = data.sessions || [];
            } catch (error) {
                alert(error.message);
            }
        },

        async loadSession(sessionId) {
            this.sessionId = sessionId;
            this.activeNav = "newChat";
            this.showHistorySidebar = false;

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`);
                if (!response.ok) {
                    throw new Error("加载会话失败");
                }
                const data = await response.json();
                const sessionAgentMode = data.agent_mode || data.metadata?.agent_mode || "multi";
                this.setAgentMode(sessionAgentMode);
                this.messages = (data.messages || []).map((item) => this.normalizeMessage(item, sessionAgentMode));
                this.$nextTick(() => this.scrollToBottom());
            } catch (error) {
                alert(error.message);
                this.messages = [];
            }
        },

        async deleteSession(sessionId) {
            if (!confirm(`确定删除会话 "${sessionId}" 吗？`)) {
                return;
            }

            try {
                const response = await this.authFetch(`/sessions/${encodeURIComponent(sessionId)}`, {
                    method: "DELETE"
                });
                const payload = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(payload.detail || "删除会话失败");
                }

                this.sessions = this.sessions.filter((session) => session.session_id !== sessionId);
                if (this.sessionId === sessionId) {
                    this.messages = [];
                    this.sessionId = createSessionId();
                }
            } catch (error) {
                alert(error.message);
            }
        },

        handleSettings() {
            if (!this.isAdmin) {
                alert("只有管理员可以访问后台管理");
                return;
            }
            this.activeNav = "settings";
            this.showHistorySidebar = false;
            if (this.settingsTab === "documents") {
                this.loadDocuments();
            } else if (this.settingsTab === "graph") {
                this.loadGraphOverview();
                if (this.graphSearchQuery.trim()) {
                    this.loadGraphVisualization(this.graphSearchQuery, this.selectedGraphNode?.id);
                }
            }
        },

        handleUserManagement() {
            if (!this.isAdmin) {
                alert("只有管理员可以访问用户管理");
                return;
            }
            this.activeNav = "users";
            this.showHistorySidebar = false;
            this.loadUsers();
        },

        handlePersonalKnowledge() {
            this.activeNav = "personal";
            this.showHistorySidebar = false;
            this.loadPersonalDocuments();
        },

        async loadPersonalDocuments() {
            this.personalLoading = true;
            try {
                const response = await this.authFetch("/personal/documents");
                if (!response.ok) {
                    throw new Error("加载个人文档失败");
                }
                const data = await response.json();
                this.personalDocuments = data.documents || [];
            } catch (error) {
                alert(error.message);
            } finally {
                this.personalLoading = false;
            }
        },

        async handlePersonalFileUpload(event) {
            const file = event.target.files[0];
            if (!file) return;

            this.personalUploading = true;
            try {
                const formData = new FormData();
                formData.append("file", file);

                const response = await this.authFetch("/personal/documents/upload", {
                    method: "POST",
                    body: formData,
                });

                if (!response.ok) {
                    throw new Error("上传失败");
                }

                await response.json();
                await this.loadPersonalDocuments();
                event.target.value = "";
            } catch (error) {
                alert(error.message);
            } finally {
                this.personalUploading = false;
            }
        },

        async deletePersonalDocument(filename) {
            if (!confirm(`确定删除 "${filename}" 吗？`)) {
                return;
            }
            try {
                const response = await this.authFetch(`/personal/documents/${encodeURIComponent(filename)}`, {
                    method: "DELETE",
                });
                if (!response.ok) {
                    throw new Error("删除失败");
                }
                await this.loadPersonalDocuments();
            } catch (error) {
                alert(error.message);
            }
        },

        async searchPersonalGraph() {
            if (!this.personalGraphQuery.trim()) return;
            try {
                const response = await this.authFetch(`/personal/graph/search?query=${encodeURIComponent(this.personalGraphQuery)}`);
                if (!response.ok) {
                    throw new Error("搜索失败");
                }
                const data = await response.json();
                this.personalGraphResults = data.results || [];
            } catch (error) {
                alert(error.message);
            }
        },

        switchSettingsTab(tab) {
            this.settingsTab = tab;
            if (this.settingsTab === "documents") {
                this.loadDocuments();
            } else if (this.settingsTab === "graph") {
                this.loadGraphOverview();
                this.loadGraphSources();
                if (this.graphSearchQuery.trim()) {
                    this.loadGraphVisualization(this.graphSearchQuery, this.selectedGraphNode?.id);
                }
            } else if (this.settingsTab === "users") {
                this.loadUsers();
            }
        },

        async loadDocuments() {
            if (!this.isAdmin) return;
            this.documentsLoading = true;
            try {
                const response = await this.authFetch("/documents");
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "加载文档失败");
                }
                this.documents = data.documents || [];
            } catch (error) {
                alert(error.message);
            } finally {
                this.documentsLoading = false;
            }
        },

        handleFileSelect(event) {
            const files = event.target.files;
            this.selectedFile = files && files.length ? files[0] : null;
            this.uploadProgress = "";
        },

        async uploadDocument() {
            if (!this.selectedFile) {
                alert("请先选择文件");
                return;
            }

            this.isUploading = true;
            this.uploadProgress = "正在上传并写入向量库...";
            try {
                const formData = new FormData();
                formData.append("file", this.selectedFile);

                const response = await this.authFetch("/documents/upload", {
                    method: "POST",
                    body: formData
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "上传失败");
                }

                this.uploadProgress = data.message || "上传完成";
                this.selectedFile = null;
                if (this.$refs.fileInput) {
                    this.$refs.fileInput.value = "";
                }
                await this.loadDocuments();
            } catch (error) {
                this.uploadProgress = `上传失败：${error.message}`;
            } finally {
                this.isUploading = false;
            }
        },

        async deleteDocument(filename) {
            if (!confirm(`确定删除文档 "${filename}" 吗？这会移除对应向量数据。`)) {
                return;
            }

            try {
                const response = await this.authFetch(`/documents/${encodeURIComponent(filename)}`, {
                    method: "DELETE"
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "删除失败");
                }
                await this.loadDocuments();
            } catch (error) {
                alert(error.message);
            }
        },

        async loadGraphOverview() {
            if (!this.isAdmin) return;
            try {
                const response = await this.authFetch("/graph/overview");
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "加载图谱概览失败");
                }
                this.graphOverview = {
                    ...createEmptyGraphOverview(),
                    ...data
                };
            } catch (error) {
                this.graphOverview = {
                    ...createEmptyGraphOverview(),
                    message: error.message
                };
            }
        },

        mergeGraphJob(job) {
            const jobs = [job, ...(this.graphOverview.last_jobs || []).filter((item) => item.job_id !== job.job_id)];
            this.graphOverview = {
                ...this.graphOverview,
                last_jobs: jobs.slice(0, 6)
            };
        },

        async deleteGraphJob(jobId) {
            if (!confirm('确定要删除这个构建任务记录吗？\n\n注意：如果任务正在运行，将会被停止。')) {
                return;
            }
            try {
                const response = await this.authFetch(`/graph/jobs/${jobId}`, {
                    method: 'DELETE'
                });
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || '删除失败');
                }
                // 如果删除的是当前活动任务，清除它
                if (this.graphActiveJob && this.graphActiveJob.job_id === jobId) {
                    this.graphActiveJob = null;
                }
                // 重新加载概览，刷新任务列表
                await this.loadGraphOverview();
            } catch (error) {
                alert(error.message);
            }
        },

        stopGraphPolling() {
            if (this.graphPollingTimer) {
                clearInterval(this.graphPollingTimer);
                this.graphPollingTimer = null;
            }
        },

        async startGraphBuild(graphType) {
            if (!this.isAdmin) return;
            this.graphBuildLoading = graphType;
            try {
                const selectedDocs = this.graphSelectFiles && this.graphSelectedFiles.length > 0
                    ? this.graphSelectedFiles
                    : [];
                const response = await this.authFetch("/graph/build", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        graph_type: graphType,
                        rebuild: this.graphRebuild,
                        selected_documents: selectedDocs
                    })
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "创建构建任务失败");
                }
                this.graphActiveJob = data;
                this.mergeGraphJob(data);
                this.pollGraphJob(data.job_id);
            } catch (error) {
                alert(error.message);
            } finally {
                this.graphBuildLoading = "";
            }
        },

        async loadGraphSources() {
            try {
                const graphType = 'all';
                const response = await this.authFetch(`/graph/sources?graph_type=${graphType}`);
                if (!response.ok) return;
                const data = await response.json();
                this.graphSources = data.sources || [];
            } catch (error) {
                console.error("加载图谱源文件失败:", error);
            }
        },

        toggleSelectAllFiles() {
            if (this.graphSelectedFiles.length === this.graphSources.length) {
                this.graphSelectedFiles = [];
            } else {
                this.graphSelectedFiles = this.graphSources.map(s => s.filename);
            }
        },

        async loadUsers() {
            this.usersLoading = true;
            try {
                const response = await this.authFetch("/admin/users");
                if (!response.ok) {
                    throw new Error("加载用户列表失败");
                }
                const data = await response.json();
                this.adminUsers = data.users || [];
            } catch (error) {
                alert(error.message);
            } finally {
                this.usersLoading = false;
            }
        },

        async showUserSessions(username) {
            this.selectedUserUsername = username;
            try {
                const response = await this.authFetch(`/admin/users/${encodeURIComponent(username)}/sessions`);
                if (!response.ok) {
                    throw new Error("加载用户会话失败");
                }
                const data = await response.json();
                this.selectedUserSessions = data.sessions || [];
            } catch (error) {
                alert(error.message);
            }
        },

        async deleteUser(username) {
            if (!confirm(`确定删除用户 "${username}" 吗？该操作不可恢复。`)) {
                return;
            }
            try {
                const response = await this.authFetch(`/admin/users/${encodeURIComponent(username)}`, {
                    method: "DELETE"
                });
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || "删除用户失败");
                }
                await this.loadUsers();
            } catch (error) {
                alert(error.message);
            }
        },

        async deleteSession(sessionId, isAdmin = false) {
            const url = isAdmin ? `/admin/sessions/${encodeURIComponent(sessionId)}` : `/sessions/${encodeURIComponent(sessionId)}`;
            const method = isAdmin ? "DELETE" : "DELETE";

            if (!confirm(`确定删除会话 "${sessionId}" 吗？`)) {
                return;
            }
            try {
                const response = await this.authFetch(url, { method });
                if (!response.ok) {
                    const data = await response.json().catch(() => ({}));
                    throw new Error(data.detail || "删除会话失败");
                }
                if (isAdmin && this.selectedUserUsername) {
                    await this.showUserSessions(this.selectedUserUsername);
                } else {
                    this.sessions = this.sessions.filter(s => s.session_id !== sessionId);
                }
            } catch (error) {
                alert(error.message);
            }
        },

        pollGraphJob(jobId) {
            this.stopGraphPolling();

            const tick = async () => {
                try {
                    const response = await this.authFetch(`/graph/jobs/${encodeURIComponent(jobId)}`);
                    const data = await response.json().catch(() => ({}));
                    if (!response.ok) {
                        throw new Error(data.detail || "轮询构建任务失败");
                    }
                    this.graphActiveJob = data;
                    this.mergeGraphJob(data);
                    if (FINAL_JOB_STATUSES.has(data.status)) {
                        this.stopGraphPolling();
                        await this.loadGraphOverview();
                        if (this.graphSearchQuery.trim()) {
                            await this.loadGraphVisualization(this.graphSearchQuery, this.selectedGraphNode?.id);
                        }
                    }
                } catch (error) {
                    this.stopGraphPolling();
                    console.warn("Graph polling stopped:", error);
                }
            };

            void tick();
            this.graphPollingTimer = setInterval(() => {
                void tick();
            }, 2000);
        },

        async searchGraph() {
            const query = this.graphSearchQuery.trim();
            if (!query) {
                alert("请输入图谱关键词");
                return;
            }

            this.graphLoadingSearch = true;
            try {
                const params = new URLSearchParams({
                    query,
                    limit: "12"
                });
                const response = await this.authFetch(`/graph/search?${params.toString()}`);
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "图谱检索失败");
                }
                this.graphSearchResults = data.results || [];
                const focusId = this.graphSearchResults[0]?.id || null;
                await this.loadGraphVisualization(query, focusId);
                if (!this.graphSearchResults.length) {
                    this.selectedGraphNode = null;
                }
            } catch (error) {
                alert(error.message);
            } finally {
                this.graphLoadingSearch = false;
            }
        },

        async loadGraphVisualization(query = this.graphSearchQuery, focusNodeId = null) {
            const keyword = (query || "").trim();
            if (!keyword) {
                this.graphVisualization = { nodes: [], edges: [], summary: {} };
                this.selectedGraphNode = null;
                this.destroyGraph();
                return;
            }

            this.graphLoadingVisualization = true;
            this.pendingGraphNodeId = focusNodeId;
            try {
                const params = new URLSearchParams({
                    query: keyword,
                    limit: "12",
                    hops: String(this.graphHops)
                });
                const response = await this.authFetch(`/graph/visualization?${params.toString()}`);
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "加载图谱视图失败");
                }
                this.graphVisualization = {
                    nodes: data.nodes || [],
                    edges: data.edges || [],
                    summary: data.summary || {}
                };
                this.$nextTick(() => this.renderGraph());
            } catch (error) {
                this.graphVisualization = { nodes: [], edges: [], summary: { message: error.message } };
                this.selectedGraphNode = null;
                this.destroyGraph();
            } finally {
                this.graphLoadingVisualization = false;
            }
        },

        destroyGraph() {
            if (this.graphCy) {
                this.graphCy.destroy();
                this.graphCy = null;
            }
        },

        renderGraph() {
            this.destroyGraph();
            const container = this.$refs.graphCanvas;
            const nodes = this.graphVisualization.nodes || [];
            const edges = this.graphVisualization.edges || [];

            if (!container || !nodes.length || typeof cytoscape === "undefined") {
                return;
            }

            const elements = [
                ...nodes.map((node) => ({
                    data: {
                        id: node.id,
                        label: node.label,
                        type: node.type
                    }
                })),
                ...edges.map((edge) => ({
                    data: {
                        id: edge.id,
                        source: edge.source,
                        target: edge.target,
                        label: edge.label,
                        type: edge.type
                    }
                }))
            ];

            this.graphCy = cytoscape({
                container,
                elements,
                minZoom: 0.4,
                maxZoom: 2.5,
                wheelSensitivity: 0.18,
                style: [
                    {
                        selector: "node",
                        style: {
                            label: "data(label)",
                            "text-wrap": "wrap",
                            "text-max-width": 120,
                            "font-size": 12,
                            color: "#18344d",
                            "background-color": "#dbeafe",
                            "border-width": 2,
                            "border-color": "#4f83cc",
                            width: 42,
                            height: 42
                        }
                    },
                    {
                        selector: 'node[type = "Law"]',
                        style: {
                            "background-color": "#d7f5e8",
                            "border-color": "#20a464",
                            shape: "round-rectangle",
                            width: 68,
                            height: 48
                        }
                    },
                    {
                        selector: 'node[type = "LawArticle"]',
                        style: {
                            "background-color": "#fff2d7",
                            "border-color": "#d48b1f",
                            shape: "round-rectangle",
                            width: 62,
                            height: 44
                        }
                    },
                    {
                        selector: 'node[type = "Case"]',
                        style: {
                            "background-color": "#ffe2d8",
                            "border-color": "#d9673d",
                            shape: "diamond",
                            width: 56,
                            height: 56
                        }
                    },
                    {
                        selector: 'node[type = "LegalConcept"], node[type = "ProcedureConcept"], node[type = "PenaltyType"]',
                        style: {
                            "background-color": "#ede4ff",
                            "border-color": "#7a56cc",
                            shape: "ellipse"
                        }
                    },
                    {
                        selector: "node.is-active",
                        style: {
                            "border-width": 4,
                            "border-color": "#0f172a"
                        }
                    },
                    {
                        selector: "edge",
                        style: {
                            width: 2,
                            "line-color": "#94a3b8",
                            "target-arrow-color": "#94a3b8",
                            "target-arrow-shape": "triangle",
                            "curve-style": "bezier",
                            label: "data(label)",
                            "font-size": 10,
                            color: "#475569",
                            "text-background-color": "#ffffff",
                            "text-background-opacity": 0.85,
                            "text-background-padding": 2
                        }
                    }
                ],
                layout: {
                    name: nodes.length > 8 ? "cose" : "breadthfirst",
                    animate: true,
                    fit: true,
                    padding: 32,
                    spacingFactor: 1.15
                }
            });

            this.graphCy.on("tap", "node", (event) => {
                this.openGraphNode(event.target.id());
            });

            const focusNodeId = nodes.some((node) => node.id === this.pendingGraphNodeId)
                ? this.pendingGraphNodeId
                : nodes[0].id;
            this.pendingGraphNodeId = null;
            this.openGraphNode(focusNodeId);
        },

        openGraphNode(nodeId) {
            const node = (this.graphVisualization.nodes || []).find((item) => item.id === nodeId);
            if (!node) {
                return;
            }

            const relationCount = (this.graphVisualization.edges || []).filter(
                (edge) => edge.source === nodeId || edge.target === nodeId
            ).length;

            this.selectedGraphNode = {
                ...node,
                relationCount,
                summary: this.summarizeGraphProperties(node.properties || {})
            };

            if (this.graphCy) {
                this.graphCy.nodes().removeClass("is-active");
                const target = this.graphCy.$id(nodeId);
                if (target && target.length) {
                    target.addClass("is-active");
                }
            }
        },

        async focusGraphResult(item) {
            const query = item.label || this.graphSearchQuery;
            await this.loadGraphVisualization(query, item.id);
            this.selectedGraphNode = {
                ...item,
                relationCount: this.selectedGraphNode?.relationCount || 0,
                summary: item.summary || this.summarizeGraphProperties(item.properties || {})
            };
        },

        toggleRetrievedDocs(messageIndex) {
            const message = this.messages[messageIndex];
            if (message) {
                message.showRetrievedDocs = !message.showRetrievedDocs;
            }
        },

        openCorrectModal(step, messageIndex) {
            if (!this.canCorrectStep(step)) {
                return;
            }
            this.currentCorrectStep = step;
            this.currentMessageIndex = messageIndex;
            this.correctedData = JSON.stringify(step.result, null, 2);
            this.showCorrectModal = true;
        },

        closeCorrectModal() {
            this.showCorrectModal = false;
            this.currentCorrectStep = null;
            this.currentMessageIndex = null;
            this.correctedData = "";
        },

        async submitCorrection() {
            if (!this.currentCorrectStep) {
                return;
            }

            let correctedPayload;
            try {
                correctedPayload = JSON.parse(this.correctedData);
            } catch (error) {
                alert("请输入合法 JSON");
                return;
            }

            const stepKey = this.inferStepKey(this.currentCorrectStep);
            if (!stepKey) {
                alert("当前步骤不支持修正");
                return;
            }

            this.isCorrecting = true;
            try {
                const response = await this.authFetch(`/agent/correct/${encodeURIComponent(stepKey)}`, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(correctedPayload)
                });
                const data = await response.json().catch(() => ({}));
                if (!response.ok) {
                    throw new Error(data.detail || "提交修正失败");
                }

                const target = this.messages[this.currentMessageIndex];
                if (target) {
                    const report = data.result || {};
                    target.text = this.formatFinalReport(report);
                    target.ragTrace = {
                        ...(target.ragTrace || {}),
                        final_report: report
                    };
                }
                this.closeCorrectModal();
            } catch (error) {
                alert(error.message);
            } finally {
                this.isCorrecting = false;
            }
        }
    },
    watch: {
        messages: {
            handler() {
                this.$nextTick(() => this.scrollToBottom());
            },
            deep: true
        },
        graphHops(newValue, oldValue) {
            if (
                newValue !== oldValue &&
                this.isAdmin &&
                this.activeNav === "settings" &&
                this.settingsTab === "graph" &&
                this.graphSearchQuery.trim()
            ) {
                this.loadGraphVisualization(this.graphSearchQuery, this.selectedGraphNode?.id);
            }
        }
    }
}).mount("#app");
