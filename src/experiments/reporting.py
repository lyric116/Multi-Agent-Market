from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Mapping, Sequence


def generate_experiment_report(
    result: Mapping[str, Any],
    *,
    output_path: str | Path,
) -> Dict[str, str]:
    output_base = Path(output_path)
    report_path = output_base.with_suffix(".report.md")
    charts_path = output_base.with_suffix(".charts.json")
    summary_path = output_base.with_suffix(".summary.json")

    chart_data = build_chart_data(result)
    presentation_summary = build_presentation_summary(result)
    report_markdown = build_markdown_report(
        result=result,
        chart_data=chart_data,
        presentation_summary=presentation_summary,
    )

    report_path.write_text(report_markdown, encoding="utf-8")
    charts_path.write_text(
        json.dumps(chart_data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(presentation_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "report_markdown": str(report_path),
        "chart_data": str(charts_path),
        "presentation_summary": str(summary_path),
    }


def build_chart_data(result: Mapping[str, Any]) -> Dict[str, Any]:
    snapshots = list(result.get("snapshots", []) or [])
    risk_events = list(result.get("risk_events", []) or [])
    advisor_history = list(result.get("advisor_history", []) or [])

    price_series = []
    spread_series = []
    volume_series = []
    depth_series = []
    agent_value_series = []

    for snapshot in snapshots:
        step = int(snapshot.get("step", 0) or 0)
        date = snapshot.get("date")
        for symbol, price in (snapshot.get("prices", {}) or {}).items():
            price_series.append({"step": step, "date": date, "symbol": symbol, "price": price})
        for symbol, spread in (snapshot.get("spreads", {}) or {}).items():
            spread_series.append({"step": step, "date": date, "symbol": symbol, "spread": spread})
        for symbol, volume in (snapshot.get("volumes", {}) or {}).items():
            volume_series.append({"step": step, "date": date, "symbol": symbol, "volume": volume})
        for symbol, depth in (snapshot.get("depths", {}) or {}).items():
            depth_series.append({"step": step, "date": date, "symbol": symbol, "depth": depth})
        for agent_id, value in (snapshot.get("agent_values", {}) or {}).items():
            agent_value_series.append(
                {"step": step, "date": date, "agent_id": agent_id, "portfolio_value": value}
            )

    advisor_series = [
        {
            "step": int(card.get("updated_step", 0) or 0),
            "symbol": card.get("symbol"),
            "action": card.get("action"),
            "confidence": card.get("confidence"),
            "current_price": card.get("current_price"),
        }
        for card in advisor_history
    ]

    reject_reasons: Dict[str, int] = {}
    for event in risk_events:
        reason = _normalize_reason(event.get("reason"))
        reject_reasons[reason] = reject_reasons.get(reason, 0) + 1

    return {
        "price_series": price_series,
        "spread_series": spread_series,
        "volume_series": volume_series,
        "depth_series": depth_series,
        "agent_value_series": agent_value_series,
        "advisor_series": advisor_series,
        "risk_reject_reasons": reject_reasons,
    }


def build_presentation_summary(result: Mapping[str, Any]) -> Dict[str, Any]:
    experiment = result.get("experiment", {}) or {}
    summary = result.get("summary", {}) or {}
    metrics = result.get("metrics", {}) or {}
    returns = metrics.get("returns", {}) or {}
    risk = metrics.get("risk", {}) or {}
    trading = metrics.get("trading_behavior", {}) or {}
    advisor = metrics.get("advisor", {}) or {}

    highlights = [
        f"总收益率 {returns.get('total_return_pct', 0.0):.2f}%，最大回撤 {risk.get('max_drawdown', 0.0) * 100:.2f}%。",
        f"总成交 {summary.get('trade_count', 0)} 笔，风控拒单 {summary.get('risk_reject_count', 0)} 次。",
        (
            f"Advisor 命中率 {float(advisor.get('hit_rate') or 0.0) * 100:.2f}% ，"
            f"平均置信度 {float(advisor.get('avg_confidence') or 0.0):.2f}。"
            if advisor.get("enabled")
            else "Advisor 未启用，本次不展示建议命中率。"
        ),
    ]
    caveats = [
        "结论仅适用于当前模拟数据、参数和随机种子。",
        "若启用了 mock LLM 或启发式代理，结果不代表真实在线模型表现。",
        "系统定位为模拟研究与演示，不构成实盘投资建议。",
    ]

    return {
        "experiment_name": experiment.get("experiment_name", "unnamed_experiment"),
        "headline": _build_headline(result),
        "highlights": highlights,
        "caveats": caveats,
        "suggested_talking_points": [
            "先展示价格与成交，再展示 Agent trace 与风控拒单。",
            "用收益/回撤/命中率说明机制变化，不夸大收益能力。",
            "强调这是多智能体投研与风险演练系统，而非自动实盘承诺。",
        ],
        "metrics_snapshot": {
            "total_return_pct": returns.get("total_return_pct", 0.0),
            "max_drawdown": risk.get("max_drawdown", 0.0),
            "trade_count": summary.get("trade_count", 0),
            "risk_reject_count": summary.get("risk_reject_count", 0),
            "hold_decisions": trading.get("hold_decisions", 0),
        },
    }


def build_markdown_report(
    *,
    result: Mapping[str, Any],
    chart_data: Mapping[str, Any],
    presentation_summary: Mapping[str, Any],
) -> str:
    experiment = result.get("experiment", {}) or {}
    summary = result.get("summary", {}) or {}
    metrics = result.get("metrics", {}) or {}
    returns = metrics.get("returns", {}) or {}
    risk = metrics.get("risk", {}) or {}
    trading = metrics.get("trading_behavior", {}) or {}
    risk_controls = metrics.get("risk_controls", {}) or {}
    advisor = metrics.get("advisor", {}) or {}
    market_quality = metrics.get("market_quality", {}) or {}

    agent_lines = [
        f"- `{agent.get('agent_id')}`: `{agent.get('type')}`"
        for agent in (experiment.get("agents", []) or [])
    ] or ["- 无显式 Agent 配置"]

    key_events = _build_key_event_lines(result)
    price_summary = _build_price_summary(chart_data.get("price_series", []))

    lines = [
        f"# 实验报告：{experiment.get('experiment_name', 'unnamed_experiment')}",
        "",
        "## 实验配置",
        f"- 股票：{', '.join(experiment.get('symbols', []) or []) or 'n/a'}",
        f"- 数据区间：{experiment.get('data_start') or '未指定'} ~ {experiment.get('data_end') or '未指定'}",
        f"- 初始资金：{experiment.get('initial_cash', 0.0)}",
        f"- 仿真步数：{summary.get('completed_steps', 0)}",
        f"- 启用新闻：{experiment.get('enable_news', False)}",
        f"- 启用风控：{experiment.get('enable_risk', False)}",
        f"- 启用 LLM：{(experiment.get('llm') or {}).get('enable_llm_agents', False)}",
        "",
        "## Agent 列表",
        *agent_lines,
        "",
        "## 价格曲线摘要",
        f"- {price_summary}",
        f"- 市场价格波动率：{float(market_quality.get('price_volatility', 0.0)) * 100:.2f}%",
        f"- 平均成交量：{market_quality.get('avg_volume', 0.0)}",
        f"- 平均盘口深度：{market_quality.get('avg_depth', 0.0)}",
        "",
        "## 交易行为统计",
        f"- 总订单数：{trading.get('total_orders', 0)}",
        f"- 成交笔数：{summary.get('trade_count', 0)}",
        f"- 观望决策数：{trading.get('hold_decisions', 0)}",
        f"- 换手率：{float(trading.get('turnover', 0.0)) * 100:.2f}%",
        f"- 平均持仓周期：{trading.get('avg_holding_period', 0.0)} tick",
        "",
        "## 收益与风险指标",
        f"- 初始资产：{returns.get('initial_assets', 0.0)}",
        f"- 最终资产：{returns.get('final_assets', 0.0)}",
        f"- 总收益率：{returns.get('total_return_pct', 0.0):.2f}%",
        f"- 最大回撤：{float(risk.get('max_drawdown', 0.0)) * 100:.2f}%",
        f"- 简单夏普：{risk.get('simple_sharpe', 0.0)}",
        "",
        "## 风控审计摘要",
        f"- 风控状态：{risk_controls.get('status', 'unknown')}",
        f"- 拒单次数：{summary.get('risk_reject_count', 0)}",
        f"- 主要拒单原因：{json.dumps(risk_controls.get('reject_reasons', {}), ensure_ascii=False)}",
        "",
        "## Advisor 摘要",
        f"- Advisor 启用：{advisor.get('enabled', False)}",
        f"- 建议次数：{advisor.get('suggestion_count', 0)}",
        f"- 建议命中率：{_format_optional_pct(advisor.get('hit_rate'))}",
        f"- 平均置信度：{advisor.get('avg_confidence') if advisor.get('avg_confidence') is not None else 'n/a'}",
        "",
        "## 关键事件回放",
        *key_events,
        "",
        "## 实验结论",
        f"- {presentation_summary.get('headline', '本次实验没有产生足够的结论样本。')}",
        *[f"- {item}" for item in presentation_summary.get("highlights", [])],
        "",
        "## 局限性说明",
        *[f"- {item}" for item in presentation_summary.get("caveats", [])],
    ]
    return "\n".join(lines) + "\n"


def _build_headline(result: Mapping[str, Any]) -> str:
    metrics = result.get("metrics", {}) or {}
    returns = metrics.get("returns", {}) or {}
    risk = metrics.get("risk", {}) or {}
    risk_controls = metrics.get("risk_controls", {}) or {}

    total_return = float(returns.get("total_return", 0.0) or 0.0)
    max_drawdown = float(risk.get("max_drawdown", 0.0) or 0.0)
    reject_count = int(risk_controls.get("reject_count", 0) or 0)

    if total_return > 0 and max_drawdown <= 0.05:
        base = "当前配置在模拟环境中取得了正收益且回撤相对可控。"
    elif total_return > 0:
        base = "当前配置取得了正收益，但回撤仍然偏高，需要继续约束风险。"
    elif total_return < 0:
        base = "当前配置未稳定改善收益，仍需继续优化交易与风控逻辑。"
    else:
        base = "当前配置总体持平，说明机制变化更多体现在行为而非收益。"

    if reject_count > 0:
        return f"{base} 风控模块在本次实验中拦截了 {reject_count} 次订单，确实改变了行为路径。"
    return f"{base} 这些结论仅反映当前模拟条件。"


def _build_price_summary(price_series: Sequence[Mapping[str, Any]]) -> str:
    if not price_series:
        return "无价格序列。"
    grouped: Dict[str, List[float]] = {}
    for item in price_series:
        grouped.setdefault(str(item.get("symbol") or ""), []).append(float(item.get("price", 0.0) or 0.0))
    parts = []
    for symbol, series in grouped.items():
        if not series:
            continue
        change_pct = 0.0 if series[0] == 0 else (series[-1] - series[0]) / series[0]
        parts.append(
            f"{symbol} 从 {series[0]:.2f} 变到 {series[-1]:.2f}，区间涨跌 {change_pct * 100:.2f}%"
        )
    return "；".join(parts) or "无有效价格序列。"


def _build_key_event_lines(result: Mapping[str, Any]) -> List[str]:
    lines: List[str] = []
    for trade in list(result.get("trade_events", []) or [])[:3]:
        lines.append(
            f"- 成交：{trade.get('symbol')} {trade.get('quantity')} @ {trade.get('price')} "
            f"({trade.get('buyer_id')} vs {trade.get('seller_id')})"
        )
    for event in list(result.get("risk_events", []) or [])[:3]:
        lines.append(
            f"- 风控：{event.get('agent_id')} {event.get('symbol')} 被拒，原因：{event.get('reason')}"
        )
    for card in list(result.get("advisor_history", []) or [])[:3]:
        lines.append(
            f"- 建议：{card.get('symbol')} -> {card.get('action')} "
            f"(置信度 {card.get('confidence')}, step {card.get('updated_step')})"
        )
    if not lines:
        return ["- 本次实验没有记录到关键交易、拒单或建议事件。"]
    return lines


def _normalize_reason(reason: Any) -> str:
    text = str(reason or "").strip()
    if not text:
        return "unknown"
    if ":" in text:
        return text.split(":", 1)[0].strip()
    return text


def _format_optional_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.2f}%"
