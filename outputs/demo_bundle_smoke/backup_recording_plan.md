# 备用录屏方案

1. 先录制 A2：新闻进入市场与 Advisor 建议变化。
2. 再录制 B2：风险订单被拦截与审计记录。
3. 再录制 C2：LLM/mock 策略 trace。
4. 最后录制 D2：Bull/Bear/Advisor/Evaluator 联动与报告页面。

若现场网络不稳定，直接运行下列 mock 命令后录屏：
`env LLM_API_KEY= GLM_API_KEY= ZHIPU_API_KEY= BIGMODEL_API_KEY= OPENAI_API_KEY= MINIMAX_API_KEY= DEEPSEEK_API_KEY= DASHSCOPE_API_KEY= OPENROUTER_API_KEY= ./.venv/bin/python -c "from src.experiments.showcase import run_showcase_suite; run_showcase_suite(output_dir='outputs/experiments/demo_mock')"`
