# 演示预检与答辩问答

## 预检清单
- dashboard 可以稳定刷新。
- Agent trace 可以看到观察、动作和结果。
- Advisor 建议卡片和建议历史可见。
- 风控拒单记录可见。
- 实验报告和图表数据可打开。
- mock 兜底命令可运行。

## 可能被问到的问题
- 这个系统是否直接用于实盘？
  回答：不是。它是模拟研究与智能投研辅助系统，不构成实盘投资建议。
- LLM 失效时怎么办？
  回答：可以切到 mock 兜底模式，核心演示仍可完成。
- 为什么不仅看收益？
  回答：我们同时展示回撤、风控拒单、解释性和建议命中率，避免只看单一指标。
- 多 Agent 协作的价值是什么？
  回答：可以把看多、看空、风控和事后评估拆开，减少单一 Agent 独白式判断。

## mock 模式命令
- `env LLM_API_KEY= GLM_API_KEY= ZHIPU_API_KEY= BIGMODEL_API_KEY= OPENAI_API_KEY= MINIMAX_API_KEY= DEEPSEEK_API_KEY= DASHSCOPE_API_KEY= OPENROUTER_API_KEY= ./.venv/bin/python -c "from src.experiments.showcase import run_showcase_suite; run_showcase_suite(output_dir='outputs/experiments/demo_mock')"`
