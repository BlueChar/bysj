# Lawchat - 行政处罚智能研判系统

基于知识图谱和大语言模型的垂直领域问答系统，面向市场监管行政处罚场景。

## 功能特性

- **智能问答**：基于RAG的法规检索与问答
- **知识图谱增强检索**：法规图谱、案例图谱的构建与检索
- **文档管理**：支持PDF、Word、Excel等多种文档格式上传与解析
- **可视化图谱**：交互式图谱检索与可视化展示
- **用户管理**：管理员与普通用户角色管理

## 技术栈

### 后端
- **框架**: FastAPI 0.115+
- **语言**: Python 3.10+
- **向量数据库**: Milvus 2.5.14
- **知识图谱**: Neo4j
- **关系数据库**: PostgreSQL 15
- **缓存**: Redis 7
- **AI框架**: LangChain
- **嵌入模型**: Sentence Transformers

### 前端
- **框架**: Vue 3（CDN方式，无构建工具）
- **可视化**: Cytoscape.js
- **图标**: Font Awesome 6.4.0
- **Markdown**: Marked.js
- **代码高亮**: Highlight.js 11.7.0

## 快速开始

### 环境要求
- Docker 20+
- Docker Compose 2+
- Python 3.10+

### 启动服务

```bash
# 进入项目目录
cd Lawchat

# 启动所有服务（后台运行）
docker-compose up -d

# 查看服务状态
docker-compose ps
```

### 服务端口

| 服务 | 端口 | 说明 |
|------|------|------|
| 前端 | 8080 | 应用入口 |
| 后端API | 8000 | FastAPI服务 |
| PostgreSQL | 5432 | 主数据库 |
| Redis | 6379 | 缓存服务 |
| Milvus | 19530 | 向量数据库 |
| Neo4j | 7474/7687 | 知识图谱 |
| MinIO | 9000/9001 | 对象存储 |

### 启动后端服务

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt

# 启动后端
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### 访问应用

- **前端**: http://localhost:8080
- **后端文档**: http://localhost:8000/docs
- **Milvus管理**: http://localhost:8080（Attu）
- **Neo4j管理**: http://localhost:7474

## 项目结构

```
Lawchat/
├── backend/                    # 后端代码
│   ├── decision_agents/        # 决策智能体
│   │   ├── analyzer.py         # 分析智能体
│   │   ├── composer.py         # 文书合成智能体
│   │   ├── evidence.py         # 证据分析智能体
│   │   ├── intake.py           # 案情录入智能体
│   │   └── orchestrator.py     # 智能体编排器
│   ├── kg/                     # 知识图谱模块
│   │   ├── builder.py          # 图谱构建器
│   │   ├── extractors.py       # 信息提取器
│   │   ├── neo4j_store.py      # Neo4j存储
│   │   ├── parsers.py          # 文档解析器
│   │   ├── query_analyzer.py   # 查询分析器
│   │   ├── retriever.py        # 图谱检索器
│   │   └── service.py          # 图谱服务
│   ├── agent.py                # 智能体
│   ├── api.py                  # API路由
│   ├── app.py                  # FastAPI应用入口
│   ├── auth.py                 # 认证模块
│   ├── database.py             # 数据库连接
│   ├── embedding.py            # 嵌入服务
│   ├── rag_pipeline.py         # RAG流水线
│   └── models.py               # 数据模型
├── frontend/                   # 前端代码
│   ├── index.html              # 入口HTML
│   ├── style.css               # 样式文件
│   └── script.js               # Vue应用逻辑
├── bylw/                       # 毕业论文相关
├── docker-compose.yml          # Docker Compose配置
├── requirements.txt            # Python依赖
└── .gitignore                  # Git忽略配置
```

## 配置说明

### 环境变量

创建 `.env` 文件：

```env
# ===== Model =====
ARK_API_KEY=your_api_key
MODEL=Qwen/Qwen3.5-4B
BASE_URL=https://api.siliconflow.cn/v1
EMBEDDER=BAAI/bge-m3

# ===== LangSmith (可选) =====
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langchain_key
LANGCHAIN_PROJECT=lawchat-debug

# ===== Milvus =====
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_COLLECTION=embeddings_collection

# ===== Database / Cache =====
DATABASE_URL=postgresql+psycopg2://postgres:postgres@127.0.0.1:5432/langchain_app
REDIS_URL=redis://127.0.0.1:6379/0

# ===== Auth =====
JWT_SECRET_KEY=your_strong_secret_key
ADMIN_INVITE_CODE=lawchat-admin-2026
JWT_ALGORITHM=HS256
JWT_EXPIRE_MINUTES=1440
```

## 使用说明

### 1. 登录系统

- 访问 http://localhost:8080
- 注册账号（选择管理员或执法人员角色）
- 管理员注册需要邀请码

### 2. 上传文档

- 进入"后台管理" -> "文档管理"
- 上传PDF、Word、Excel、TXT等格式文件
- 文件会自动解析并写入Milvus向量库

### 3. 构建知识图谱

- 进入"后台管理" -> "图谱管理"
- 点击"构建法规图谱"或"构建案例图谱"
- 支持增量构建和全量重建

### 4. 智能问答

- 在对话界面输入案情描述或法规问题
- 系统会自动检索知识库并生成回答
- 支持查看检索过程和来源证据

## API接口

### 认证接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/auth/register` | POST | 用户注册 |
| `/auth/login` | POST | 用户登录 |
| `/auth/logout` | POST | 用户登出 |

### 对话接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/chat/send` | POST | 发送消息 |
| `/chat/history` | GET | 获取会话历史 |
| `/chat/sessions` | GET | 获取会话列表 |

### 文档接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/documents/upload` | POST | 上传文档 |
| `/documents/list` | GET | 获取文档列表 |
| `/documents/delete` | DELETE | 删除文档 |

### 图谱接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/graph/build` | POST | 构建图谱 |
| `/graph/search` | GET | 检索图谱 |
| `/graph/overview` | GET | 图谱概览 |

## 开发指南

### 代码风格

- 遵循PEP 8规范
- 使用类型提示
- 使用FastAPI依赖注入

### 测试

```bash
# 运行测试
pytest tests/

# 覆盖率报告
pytest --cov=backend tests/
```

### CI/CD

项目配置了GitHub Actions，自动运行测试和代码检查。

## 许可证

MIT License

## 贡献

欢迎提交Issue和PR！

## 联系方式

如有问题，请通过以下方式联系：
- 提交Issue到GitHub仓库
- 发送邮件至开发者邮箱