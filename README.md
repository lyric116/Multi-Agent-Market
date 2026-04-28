# Multiagent Market — 多智能体仿真股票交易所

基于 ReAct 的事件驱动多智能体市场仿真系统，配套赛博朋克风格实时监控仪表盘。

## 功能概览

- **订单撮合引擎**：限价单/市价单、完整订单簿（买卖盘）、撮合成交、持仓结算
- **ReAct 智能体**：每步执行完整 `observe → think → act` 循环，通过可插拔 LLM Provider + LangChain tool calling 推理下单或生成建议
- **规则型 / 展示型智能体**：做市商（MarketMaker）、动量交易（Momentum）、随机交易（Random），以及离线展示用的 mock/debate agents
- **风控拦截**：RiskAgent 在订单进入撮合前强制检查，不合规直接拒绝
- **事件总线**：基于 blinker 的 EventHub，所有模块通过事件解耦通信
- **新闻生成器**：根据价格变动自动生成模拟新闻，触发 LLM 宏观推理
- **Advisor 建议系统**：输出结构化建议卡片、历史记录、反方观点、风险提示与免责声明
- **实验评估与比赛交付**：支持可复现实验、指标报告、展示实验套件、Markdown 报告、demo bundle 和比赛交付包
- **实时仪表盘**：FastAPI WebSocket 推送，React + Plotly 可视化价格曲线、成交记录、Agent 权益、Agent trace、工具调用、风控审计与 Advisor 建议

## 项目结构

```
multiagent-market/
├── src/
│   ├── agents/
│   │   ├── BaseAgent.py          # Agent 基类
│   │   ├── ReActAgent.py         # ReAct 基类（可插拔 LLM + LangChain）
│   │   ├── llm_factory.py        # LLM provider 工厂与配置
│   │   ├── ReActAgents.py        # News / Strategy / Risk / Evaluator / Advisor agents
│   │   ├── SimpleAgents.py       # MarketMakerAgent / MomentumAgent / RandomAgent
│   │   ├── advisor_metrics.py    # Advisor 结构化指标摘要
│   │   ├── showcase_agents.py    # MockStrategy / Bull / Bear / MockEvaluator
│   │   └── tool/
│   │       ├── marketTools.py    # 行情、账户、下单工具
│   │       ├── news_tools.py     # 新闻查询工具
│   │       ├── memory_tools.py   # 记忆读写工具
│   │       └── create_tools.py   # 工具集合工厂
│   ├── data/
│   │   ├── pipeline.py           # 数据加载 / DataFeed
│   │   └── NewsGenerator.py      # 模拟新闻生成器
│   ├── environment/
│   │   ├── event_hub.py          # EventHub 事件总线
│   │   └── simulation.py         # 仿真主循环
│   ├── market/
│   │   ├── models/
│   │   │   ├── exchange.py       # 交易所（撮合、结算、风控）
│   │   │   ├── orderbook.py      # 订单簿
│   │   │   └── order.py          # 订单 / 成交数据模型
│   │   └── client.py             # Agent 用市场客户端
│   ├── experiments/
│   │   ├── config.py             # 实验配置 schema
│   │   ├── runner.py             # 可复现实验运行器
│   │   ├── metrics.py            # 收益 / 风险 / 行为指标
│   │   ├── reporting.py          # Markdown 报告 / 图表数据生成
│   │   ├── showcase.py           # A/B/C/D 展示实验套件
│   │   ├── demo.py               # 演示脚本与答辩材料 bundle
│   │   └── package.py            # 比赛交付包生成器
│   ├── strategy/                 # 指标、信号、风控策略函数
│   └── server/
│       └── main.py               # FastAPI 后端 + WebSocket 推送
├── frontend/                     # React + Vite 仪表盘
│   └── src/
│       ├── App.tsx               # 主布局 + WebSocket 状态管理
│       └── components/           # 价格图表、成交记录、Agent 权益、trace、风控审计、Advisor 面板
├── configs/
│   └── experiment.template.json  # 实验配置模板
├── main.py                       # CLI 入口（纯后端仿真）
├── pyproject.toml
└── .env.example
```

## 快速开始

### 1. 安装依赖

```bash
uv sync
```



### 2. 配置环境变量

```bash
cp .env.example .env
# 默认使用 MiniMax：
# MINIMAX_API_KEY=...
#
# 或者使用 OpenAI：
LLM_PROVIDER=openai
LLM_MODEL_NAME=gpt-4.1-mini
LLM_API_KEY=...
LLM_BASE_URL=...   # OpenAI-compatible 服务可选
#
# 或者使用 GLM / Zhipu / BigModel：
LLM_PROVIDER=glm
GLM_API_KEY=...
LLM_MODEL_NAME=glm-4.5-flash
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4

如果需要跨机器访问 dashboard，请额外配置：
APP_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
APP_API_TOKEN=change-me-for-remote-access
```



### 3. 启动后端

```bash
uv run uvicorn src.server.main:app --reload --port 8000
```

### 4. 启动前端

```bash
cd frontend
npm install
npm run dev
```

浏览器访问 `http://localhost:5173`，点击"启动仿真"即可。
Dashboard 当前支持价格曲线、成交记录、Agent 权益、Agent trace、工具调用结果、风控审计记录和 Advisor 建议卡片展示。

### 5. 纯命令行运行（无前端）

```bash
uv run python main.py
```



## Agent 说明

| Agent | 类型 | 行为 |
|-------|------|------|
| MarketMakerAgent | 规则 | 双向挂单，赚取买卖价差 |
| MomentumAgent | 规则 | 动量信号驱动，跟趋势买卖 |
| RandomAgent | 规则 | 随机买卖，适合做 baseline 或扰动源 |
| NewsAgent | ReAct + LLM | 读取新闻，推理宏观情绪 |
| StrategyAgent | ReAct + LLM | 结合行情 + 记忆，推理下单信号 |
| RiskAgent | 规则拦截 | 通过 `exchange.set_risk_policy(...)` 挂到 pre-trade gate，强制检查保证金、持仓限额并拒绝违规订单 |
| EvaluatorAgent | ReAct + LLM | 汇总 PnL，输出绩效评估 |
| AdvisorAgent | 研究型建议 | 输出建议卡片、风险提示、反方观点与免责声明 |
| MockStrategyAgent | 展示 / fallback | 在 LLM 不可用时生成启发式建议或下单行为 |
| BullAgent / BearAgent / MockEvaluatorAgent | 展示 / 辩论 | 用于多 Agent 辩论、综合建议与离线评估 |

## 技术栈

- **后端**：Python 3.11+、FastAPI、uvicorn、blinker、LangChain、MiniMax / OpenAI-compatible LLM
- **前端**：React 18、Vite、TypeScript、Plotly.js
- **数据与实验**：DuckDB、pandas、可复现实验 runner、自动报告与比赛交付产物
- **包管理**：uv
