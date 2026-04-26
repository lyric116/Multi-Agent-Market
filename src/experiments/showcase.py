from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .config import AgentSpec, ExperimentConfig, LLMExperimentConfig
from .runner import ExperimentRunner


@dataclass(frozen=True)
class ShowcaseScenario:
    scenario_id: str
    group_id: str
    title: str
    description: str
    config: ExperimentConfig


def build_showcase_scenarios(
    output_dir: str = "outputs/experiments/showcase",
) -> List[ShowcaseScenario]:
    base_dir = Path(output_dir)

    def output_path(case_id: str) -> str:
        return str(base_dir / f"{case_id}.json")

    scenarios = [
        ShowcaseScenario(
            scenario_id="A1",
            group_id="A",
            title="无新闻",
            description="关闭新闻，观察价格与建议是否更平滑。",
            config=ExperimentConfig(
                experiment_name="showcase_A1_no_news",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=11,
                enable_news=False,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="mock_strategy",
                        agent_id="mock-strategy-1",
                        params={"allow_live_trading": False, "lookback_period": 3},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("A1"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="A2",
            group_id="A",
            title="有新闻",
            description="开启新闻，观察 trace 与 Advisor 是否引用新闻。",
            config=ExperimentConfig(
                experiment_name="showcase_A2_with_news",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=11,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="mock_strategy",
                        agent_id="mock-strategy-1",
                        params={"allow_live_trading": False, "lookback_period": 3},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("A2"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="B1",
            group_id="B",
            title="无风控",
            description="关闭风控，观察异常下单更容易放行。",
            config=ExperimentConfig(
                experiment_name="showcase_B1_no_risk",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=13,
                enable_news=True,
                enable_risk=False,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="momentum",
                        agent_id="mom-1",
                        params={"lookback_period": 2, "momentum_threshold": 0.0, "order_size": 10},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("B1"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="B2",
            group_id="B",
            title="有风控",
            description="开启风控，记录拒单数与审计原因。",
            config=ExperimentConfig(
                experiment_name="showcase_B2_with_risk",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=13,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="momentum",
                        agent_id="mom-1",
                        params={"lookback_period": 2, "momentum_threshold": 0.0, "order_size": 10},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("B2"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="C1",
            group_id="C",
            title="纯规则 Agent",
            description="只使用规则 Agent，作为基准组。",
            config=ExperimentConfig(
                experiment_name="showcase_C1_rules_only",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=17,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="momentum",
                        agent_id="mom-1",
                        params={"lookback_period": 3, "momentum_threshold": 0.005, "order_size": 8},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("C1"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="C2",
            group_id="C",
            title="规则 + LLM策略",
            description="规则 Agent 基础上加入 StrategyAgent；无 API 时自动退化到 mock strategy。",
            config=ExperimentConfig(
                experiment_name="showcase_C2_rules_plus_llm",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=17,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="momentum",
                        agent_id="mom-1",
                        params={"lookback_period": 3, "momentum_threshold": 0.005, "order_size": 8},
                    ),
                ],
                llm=LLMExperimentConfig(
                    enable_llm_agents=True,
                    enable_news_agent=False,
                    enable_evaluator_agent=False,
                    llm_allow_live_trading=False,
                    fallback_mode="mock",
                ),
                enable_advisor_agent=True,
                output_path=output_path("C2"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="C3",
            group_id="C",
            title="做市 + LLM策略",
            description="移除规则动量，只保留做市与 StrategyAgent。",
            config=ExperimentConfig(
                experiment_name="showcase_C3_market_maker_plus_llm",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=17,
                enable_news=True,
                enable_risk=True,
                agents=[AgentSpec(type="market_maker", agent_id="mm-1")],
                llm=LLMExperimentConfig(
                    enable_llm_agents=True,
                    enable_news_agent=False,
                    enable_evaluator_agent=False,
                    llm_allow_live_trading=False,
                    fallback_mode="mock",
                ),
                enable_advisor_agent=True,
                output_path=output_path("C3"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="D1",
            group_id="D",
            title="单 Agent 直接建议",
            description="单个策略 Agent 直接给出建议。",
            config=ExperimentConfig(
                experiment_name="showcase_D1_single_strategy",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=23,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(
                        type="mock_strategy",
                        agent_id="mock-strategy-1",
                        params={"allow_live_trading": False, "lookback_period": 3},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("D1"),
            ),
        ),
        ShowcaseScenario(
            scenario_id="D2",
            group_id="D",
            title="多 Agent 辩论建议",
            description="Bull/Bear/Risk/Advisor/Evaluator 联动，展示辩论与综合建议。",
            config=ExperimentConfig(
                experiment_name="showcase_D2_multi_agent_debate",
                symbols=["AAPL"],
                data_start="2024-01-01",
                data_end="2024-01-12",
                steps=8,
                random_seed=23,
                enable_news=True,
                enable_risk=True,
                agents=[
                    AgentSpec(type="market_maker", agent_id="mm-1"),
                    AgentSpec(type="bull", agent_id="bull-agent-1"),
                    AgentSpec(type="bear", agent_id="bear-agent-1"),
                    AgentSpec(
                        type="mock_evaluator",
                        agent_id="evaluator-agent-1",
                        params={"evaluation_lag": 2},
                    ),
                ],
                enable_advisor_agent=True,
                output_path=output_path("D2"),
            ),
        ),
    ]
    return scenarios


def run_showcase_suite(
    output_dir: str = "outputs/experiments/showcase",
    scenario_ids: Sequence[str] | None = None,
) -> Dict[str, Any]:
    scenarios = build_showcase_scenarios(output_dir=output_dir)
    selected_ids = set(scenario_ids or [scenario.scenario_id for scenario in scenarios])
    selected_scenarios = [scenario for scenario in scenarios if scenario.scenario_id in selected_ids]

    case_results = []
    for scenario in selected_scenarios:
        result = ExperimentRunner(scenario.config).run()
        case_results.append(
            {
                "scenario_id": scenario.scenario_id,
                "group_id": scenario.group_id,
                "title": scenario.title,
                "description": scenario.description,
                "output_path": result["output_path"],
                "summary": result["summary"],
                "metrics": _extract_comparison_metrics(result),
                "uses_mock_agents": any(
                    str(item.get("agent_type") or "").startswith("Mock")
                    or str(item.get("provider") or "") == "mock"
                    for item in result.get("trace_history", [])
                ),
            }
        )

    suite_summary = {
        "output_dir": str(Path(output_dir)),
        "case_ids": [item["scenario_id"] for item in case_results],
        "cases": case_results,
        "comparisons": _build_group_comparisons(case_results),
    }

    summary_path = Path(output_dir) / "showcase_suite_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(suite_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    suite_summary["summary_path"] = str(summary_path)
    return suite_summary


def _extract_comparison_metrics(result: Dict[str, Any]) -> Dict[str, Any]:
    metrics = result.get("metrics", {}) or {}
    return {
        "total_return": ((metrics.get("returns") or {}).get("total_return")),
        "max_drawdown": ((metrics.get("risk") or {}).get("max_drawdown")),
        "trade_count": ((result.get("summary") or {}).get("trade_count")),
        "risk_reject_count": ((result.get("summary") or {}).get("risk_reject_count")),
        "price_volatility": ((metrics.get("market_quality") or {}).get("price_volatility")),
        "avg_volume": ((metrics.get("market_quality") or {}).get("avg_volume")),
        "hold_decisions": ((metrics.get("trading_behavior") or {}).get("hold_decisions")),
        "advisor_hit_rate": ((metrics.get("advisor") or {}).get("hit_rate")),
        "advisor_avg_confidence": ((metrics.get("advisor") or {}).get("avg_confidence")),
    }


def _build_group_comparisons(case_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for case in case_results:
        grouped.setdefault(case["group_id"], []).append(case)

    comparisons: Dict[str, Any] = {}
    for group_id, cases in grouped.items():
        sorted_cases = sorted(cases, key=lambda item: item["scenario_id"])
        comparisons[group_id] = {
            "case_ids": [case["scenario_id"] for case in sorted_cases],
            "titles": {case["scenario_id"]: case["title"] for case in sorted_cases},
            "metric_matrix": {
                case["scenario_id"]: case["metrics"]
                for case in sorted_cases
            },
        }
    return comparisons
