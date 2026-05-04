# DM Defense Agent · 商业私信防御 Agent

> A multi-agent demo for triaging risky, low-value, and high-value direct messages.  
> 一个用于私信意图分诊、黑产剧本预警与人设安全代答的多 Agent Demo。

> **Disclaimer:** Independent research / demo project. Not affiliated with, endorsed by, or sponsored by Soul, Tantan, Kuaishou, or any platform mentioned. Brand names appear only as research context.

**Stack:** Python 3.11 · FastAPI · LangGraph · Chroma · MCP · Next.js 15 · Langfuse

[English](#english) · [中文](#中文)

## Screenshots

> Place a screenshot of the three-column UI at `assets/demo-ui.png` and it will render here.

![Three-column UI](assets/demo-ui.png)

---

## English

### Why this project?

Real commercial direct-message data is hard to obtain because of privacy and platform constraints. This project uses stranger-social defensive messaging as an isomorphic mirror of commercial DM workflows:

```text
proactive sender → uncertain-intent user → multi-turn conversation → conversion funnel
```

The defensive setting keeps the demo ethical and data-accessible while preserving the same product problem: intent triage, risk detection, safe automated response, and measurable conversation outcomes.

### What it does

| Route | Agent | User-facing output |
|------|-------|--------------------|
| 🟥 Alert | δ Scam Specialist | Scam-script match, confidence, evidence chain |
| 🟨 Managed | γ Reply Assistant | Persona-safe auto-reply for low-value messages |
| 🟩 Human | β Supervisor | High-value messages surfaced for manual reply |

### Product highlights

- **Supervisor-specialist workflow**: β routes each incoming message to alert / managed / human queues.
- **Dual-layer RAG**: scenario cards as the schema layer + tactic fingerprints as the facts layer.
- **Evidence-first alerting**: the alert panel explains which message matched which fingerprint and scenario path.
- **Persona-safe auto-reply**: replies are generated from a structured user profile and boundary constraints.
- **Evaluation harness**: recall@k, macro-F1, top-k scenario accuracy, evidence-chain hit rate, and reply acceptance workflow.

### Architecture

```mermaid
flowchart LR
    M["Incoming message"] --> S["β Supervisor<br/>DeepSeek V4 Flash"]
    S -->|"intent tags"| R{Route}
    R -->|"Risk"| D["δ Scam Specialist<br/>Qwen Max"]
    R -->|"Low value"| G["γ Reply Assistant<br/>Qwen Max"]
    R -->|"High value"| U["🟩 Human queue"]
    D --> RAG["Dual-layer RAG<br/>scenario cards + fingerprints"]
    D --> ALERT["🟥 Alert + evidence chain"]
    G --> P[("Persona profile")]
    G --> REPLY["🟨 Auto-reply"]
```

### Quick start

#### Backend

```bash
uv venv .venv --python 3.11
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

cd backend && uv pip install -e ".[dev]" && cd ..
cp .env.example .env

python scripts/build_rag_index.py
uvicorn backend.main:app --reload --port 8000
```

#### Frontend

```bash
cd frontend
pnpm install
pnpm dev
```

Open http://localhost:3000.

### API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/healthz` | Backend health check |
| `GET` | `/strangers` | Demo stranger scripts for the left-column list |
| `GET` | `/persona` | Current structured persona profile |
| `POST` | `/process_message` | Run the LangGraph workflow for one incoming message |

Example:

```bash
curl -X POST http://localhost:8000/process_message \
  -H "Content-Type: application/json" \
  -d '{"text":"在吗美女，我做虚拟币挺赚的", "history":[]}'
```

### Reproduce evaluation

This repository does not hard-code benchmark numbers. Metrics are generated locally because API keys, model versions, and latency vary by environment.

```bash
python -m backend.eval.run_eval all
python -m backend.eval.run_eval report
```

The rendered report is written to `backend/eval/reports/*.json`; `run_eval report` then composes a Markdown summary at `docs/eval_report.md` (the file is generated on demand, not checked into the repo).

### Data isolation

| Dataset | Source type | Files |
|---------|-------------|-------|
| RAG knowledge base | public anti-fraud / enforcement materials | `data/scenarios/*.json`, `data/fingerprints.jsonl` |
| Evaluation set | separate public discussions + generated-and-reviewed examples | `data/test_messages.jsonl`, `data/test_dialogs.jsonl` |

Check isolation:

```bash
python scripts/verify_isolation.py
```

---

## 中文

### 为什么做这个项目？

真实商业私信语料通常受隐私、平台协议和数据权限限制，难以直接获取。本项目用“陌生社交防御”做商业私信流程的同构镜像：

```text
主动方 → 不确定意图用户 → 多轮对话 → 转化漏斗
```

这个镜像场景保留了商业私信中最核心的问题：意图分诊、风险识别、自动回复边界、证据链解释和评测闭环，同时避免真实用户隐私与平台数据合规风险。

### 核心能力

| 路由 | Agent | 用户看到什么 |
|------|-------|--------------|
| 🟥 预警 | δ 反诈专家 | 剧本命中、置信度、引用链 |
| 🟨 托管 | γ 代答助理 | 按人设自动回掉低价值寒暄 |
| 🟩 真人 | β 分诊 Agent | 高价值消息冒泡给真人处理 |

### 设计亮点

- **多 Agent 编排**: LangGraph supervisor-specialist 模式，β 负责分诊，δ/γ 负责领域任务。
- **双层 RAG**: 剧本卡作为 schema 层，话术指纹作为 facts 层，用于生成可解释引用链。
- **意图体系**: 16 个对话级人设标 + 15 个消息级行为标，多标签 + 累积触发。
- **人设安全代答**: γ 从结构化 persona 读取回复风格和边界禁区，避免主动加微信、发自拍、透露收入等越界行为。
- **评测闭环**: 支持召回、分类、剧本判定、引用链命中率、代答接受率与三组 ablation。

### 技术栈

| 层 | 技术 |
|----|------|
| Frontend | Next.js 15 · React · Tailwind |
| Backend | FastAPI · Pydantic |
| Agent orchestration | LangGraph |
| RAG | Chroma · scenario JSON · fingerprint JSONL |
| Tool protocol | MCP |
| Observability / eval | Langfuse · pytest |
| LLM adapters | DeepSeek · Qwen · GLM-compatible OpenAI-style clients |

### 快速启动

#### 后端

```bash
uv venv .venv --python 3.11
.venv\Scripts\activate

cd backend && uv pip install -e ".[dev]" && cd ..
cp .env.example .env

python scripts/build_rag_index.py
uvicorn backend.main:app --reload --port 8000
```

#### 前端

```bash
cd frontend
pnpm install
pnpm dev
```

浏览器打开 http://localhost:3000。

### 复现评测

公开 README 不写固定指标数字。不同 API key、模型版本、网络延迟会影响结果，因此指标通过本地脚本生成：

```bash
python -m backend.eval.run_eval all
python -m backend.eval.run_eval report
```

评测结果会渲染到 `docs/eval_report.md` (按需生成, 不入库)。

### 项目结构

```text
dm-defense-agent/
├─ data/                     # 剧本卡、指纹、测试集、虚拟陌生人脚本
├─ backend/                  # FastAPI + LangGraph + RAG + MCP tools
├─ frontend/                 # Next.js 三栏 UI
├─ scripts/                  # 索引构建、数据隔离校验、数据自审
└─ README.md
```

### License

Code is released under the MIT License. See [LICENSE](LICENSE).

The demo data is derived from public anti-fraud materials, separate public discussions, and generated-and-reviewed examples. Do not use this repository to generate, optimize, or operationalize abusive messaging tactics.
