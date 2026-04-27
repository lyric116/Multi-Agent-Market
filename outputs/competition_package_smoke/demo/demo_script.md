# 比赛演示脚本

## 固定路线
1. 打开 dashboard，运行 A2，先展示价格、成交和新闻事件进入 trace。
2. 切到 Agent 面板，展示策略/Advisor 如何引用新闻变化。
3. 切换到 B2，重点展示风控拒单和风险审计记录。
4. 切换到 C2，展示 StrategyAgent 或 mock strategy 的观察 -> 决策 -> 结果。
5. 切换到 D2，展示 Bull/Bear/Advisor/Evaluator 的辩论—综合—评估链路。
6. 打开实验报告，展示收益、回撤、命中率和关键事件回放。
7. 收束到系统价值：投资教育、策略研究、风险演练、智能投研辅助。

## 固定实验
- `A2` 有新闻 | seed=11 | 开启新闻，观察 trace 与 Advisor 是否引用新闻。
- `B2` 有风控 | seed=13 | 开启风控，记录拒单数与审计原因。
- `C2` 规则 + LLM策略 | seed=17 | 规则 Agent 基础上加入 StrategyAgent；无 API 时自动退化到 mock strategy。
- `D2` 多 Agent 辩论建议 | seed=23 | Bull/Bear/Risk/Advisor/Evaluator 联动，展示辩论与综合建议。

## 备用模式
- mock 兜底命令：`env LLM_API_KEY= GLM_API_KEY= ZHIPU_API_KEY= BIGMODEL_API_KEY= OPENAI_API_KEY= MINIMAX_API_KEY= DEEPSEEK_API_KEY= DASHSCOPE_API_KEY= OPENROUTER_API_KEY= ./.venv/bin/python -c "from src.experiments.showcase import run_showcase_suite; run_showcase_suite(output_dir='outputs/experiments/demo_mock')"`
