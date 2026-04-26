from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover - optional at runtime
    np = None

from src import Exchange, Simulation
from src.agents.ReActAgents import AdvisorAgent, EvaluatorAgent, NewsAgent, RiskAgent, StrategyAgent
from src.agents.SimpleAgents import MarketMakerAgent, MomentumAgent, RandomAgent
from src.agents.llm_factory import LLMConfig
from src.agents.showcase_agents import BearAgent, BullAgent, MockEvaluatorAgent, MockStrategyAgent
from src.agents.tool.create_tools import create_all_tools
from src.data import DataFeed, DataLoader
from src.data.NewsGenerator import NewsGenerator
from src.environment.event_hub import (
    EV_NEWS,
    EV_ORDER_ACK,
    EV_ORDER_INTENT,
    EV_ORDER_REJECT,
    EV_TRADE,
    EventHub,
)

from .config import AgentSpec, ExperimentConfig
from .metrics import build_experiment_metrics
from .reporting import generate_experiment_report


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.config = config

    def run(self) -> Dict[str, Any]:
        self._set_random_seed()

        hub = EventHub()
        exchange = Exchange(initial_cash=self.config.initial_cash, hub=hub)
        news_generator = (
            NewsGenerator(hub=hub, symbols=self.config.symbols)
            if self.config.enable_news or self.config.llm.enable_news_agent
            else None
        )
        sim = Simulation(
            exchange=exchange,
            symbols=self.config.symbols,
            initial_cash=self.config.initial_cash,
            hub=hub,
            async_mode=False,
            news_generator=news_generator if self.config.enable_news else None,
        )

        data_feed = self._build_data_feed(exchange)
        sim.data_feed = data_feed

        event_log = {
            "order_intents": [],
            "order_acks": [],
            "trades": [],
            "rejections": [],
            "news": [],
        }
        hub.on(EV_ORDER_INTENT, lambda msg: event_log["order_intents"].append(msg.get("payload") or {}))
        hub.on(EV_ORDER_ACK, lambda msg: event_log["order_acks"].append(msg.get("payload") or {}))
        hub.on(EV_TRADE, lambda msg: event_log["trades"].append(msg.get("payload") or {}))
        hub.on(EV_ORDER_REJECT, lambda msg: event_log["rejections"].append(msg.get("payload") or {}))
        hub.on(EV_NEWS, lambda msg: event_log["news"].append(msg.get("payload") or {}))

        trace_agents: List[Any] = []
        background_agents: List[Any] = []
        advisor_agents: List[Any] = []
        pre_advisor_agents: List[Any] = []
        post_advisor_agents: List[Any] = []
        portfolio_agent_ids: List[str] = []
        trace_history: List[Dict[str, Any]] = []
        advisor_history: List[Dict[str, Any]] = []
        advisor_context: Dict[str, List[Dict[str, Any]]] = {"traces": []}

        configured_agents = self._register_configured_agents(
            sim=sim,
            exchange=exchange,
            news_generator=news_generator,
            advisor_history_provider=lambda: list(advisor_history),
            agent_specs=self.config.agents,
        )
        trace_agents.extend(configured_agents["registered_trace_agents"])
        pre_advisor_agents.extend(configured_agents["pre_advisor_agents"])
        post_advisor_agents.extend(configured_agents["post_advisor_agents"])
        portfolio_agent_ids.extend(configured_agents["portfolio_agent_ids"])

        if self.config.enable_risk:
            risk_agent = RiskAgent(
                agent_id="risk-agent-1",
                exchange=exchange,
                symbols=self.config.symbols,
                tools=[],
                hub=hub,
            )
            risk_agent.MAX_POSITION_PER_SYMBOL = self.config.max_position_limit
            background_agents.append(risk_agent)
            trace_agents.append(risk_agent)

        if self.config.enable_advisor_agent:
            advisor_agent = AdvisorAgent(
                agent_id="advisor-agent-1",
                exchange=exchange,
                symbols=self.config.symbols,
                news_generator=news_generator,
                trace_provider=lambda: list(advisor_context["traces"]),
            )
            advisor_agents.append(advisor_agent)

        if self.config.llm.enable_llm_agents:
            self._register_llm_agents(
                sim=sim,
                exchange=exchange,
                news_generator=news_generator,
                trace_agents=trace_agents,
                pre_advisor_agents=pre_advisor_agents,
                post_advisor_agents=post_advisor_agents,
                portfolio_agent_ids=portfolio_agent_ids,
                advisor_history_provider=lambda: list(advisor_history),
            )

        snapshots: List[Dict[str, Any]] = []
        max_steps = min(self.config.steps, data_feed.length)
        for step_index in range(max_steps):
            step_snapshot = sim.step()
            for agent in background_agents:
                agent.step()
            for agent in pre_advisor_agents:
                agent.step()

            base_traces = self._extract_agent_traces(
                trace_agents + pre_advisor_agents,
                current_step=step_index + 1,
            )
            advisor_context["traces"] = list(trace_history[-12:]) + list(base_traces)
            for advisor_agent in advisor_agents:
                advisor_agent.step()
            for agent in post_advisor_agents:
                agent.step()
            advisor_traces = self._extract_agent_traces(
                advisor_agents + post_advisor_agents,
                current_step=step_index + 1,
            )
            current_traces = list(base_traces) + list(advisor_traces)
            trace_history = self._append_history(trace_history, current_traces, limit=120)

            current_cards = self._extract_advisor_cards(advisor_agents)
            advisor_history = self._append_history(
                advisor_history,
                current_cards,
                limit=160,
                keys=("symbol", "updated_step", "action", "current_price"),
            )

            snapshots.append(
                {
                    "step": step_index + 1,
                    "date": step_snapshot.get("date"),
                    "prices": step_snapshot.get("prices", {}),
                    "spreads": step_snapshot.get("spreads", {}),
                    "volumes": step_snapshot.get("volumes", {}),
                    "depths": self._collect_depths(exchange),
                    "agent_values": self._filter_agent_values(
                        step_snapshot.get("agent_values", {}),
                        portfolio_agent_ids,
                    ),
                    "advisor_cards": current_cards,
                }
            )

        final_accounts = {
            agent_id: exchange.get_account(agent_id)
            for agent_id in (portfolio_agent_ids or list(exchange.cash_balances.keys()))
            if agent_id in exchange.cash_balances
        }
        metrics = build_experiment_metrics(
            config=self.config,
            snapshots=snapshots,
            order_intents=event_log["order_intents"],
            order_acks=event_log["order_acks"],
            trade_events=event_log["trades"],
            risk_events=event_log["rejections"],
            advisor_history=advisor_history,
            trace_history=trace_history,
            final_accounts=final_accounts,
        )
        result = {
            "experiment": self.config.model_dump(mode="json"),
            "summary": {
                "completed_steps": len(snapshots),
                "trade_count": len(event_log["trades"]),
                "risk_reject_count": len(event_log["rejections"]),
                "news_event_count": len(event_log["news"]),
                "advisor_card_count": len(advisor_history),
                "final_agent_values": {
                    agent_id: account.get("portfolio_value", 0.0)
                    for agent_id, account in final_accounts.items()
                },
                "transaction_cost_bps": self.config.transaction_cost_bps,
                "slippage_bps": self.config.slippage_bps,
            },
            "metrics": metrics,
            "snapshots": snapshots,
            "trade_events": event_log["trades"],
            "risk_events": event_log["rejections"],
            "news_events": event_log["news"],
            "trace_history": trace_history,
            "advisor_history": advisor_history,
        }
        output_path = self._write_result(result)
        result["output_path"] = str(output_path)
        result["artifacts"] = generate_experiment_report(result, output_path=output_path)
        self._write_result(result)
        return result

    def _set_random_seed(self) -> None:
        random.seed(self.config.random_seed)
        if np is not None:
            np.random.seed(self.config.random_seed)

    def _build_data_feed(self, exchange: Exchange) -> DataFeed:
        return DataFeed(
            exchange,
            self.config.symbols,
            DataLoader(),
            date_start=self.config.data_start,
            date_end=self.config.data_end,
        )

    def _register_configured_agents(
        self,
        *,
        sim: Simulation,
        exchange: Exchange,
        news_generator: NewsGenerator | None,
        advisor_history_provider: Any,
        agent_specs: List[AgentSpec],
    ) -> Dict[str, List[Any]]:
        registered_trace_agents: List[Any] = []
        pre_advisor_agents: List[Any] = []
        post_advisor_agents: List[Any] = []
        portfolio_agent_ids: List[str] = []

        for spec in agent_specs:
            if not spec.enabled:
                continue
            agent_type = spec.type.lower()
            if agent_type in {"market_maker", "momentum", "random", "mock_strategy"}:
                agent = self._build_trading_agent(spec, exchange, news_generator)
                sim.register_agent(agent, agentId=spec.agent_id)
                if callable(getattr(agent, "get_last_trace", None)):
                    registered_trace_agents.append(agent)
                portfolio_agent_ids.append(spec.agent_id)
                initial_position = int(spec.params.get("initial_position_per_symbol", 0) or 0)
                if initial_position > 0:
                    for symbol in self.config.symbols:
                        exchange.position_records[spec.agent_id][symbol] = initial_position
                continue

            if agent_type in {"bull", "bear"}:
                pre_advisor_agents.append(
                    self._build_analysis_agent(
                        spec,
                        exchange,
                        news_generator=news_generator,
                        advisor_history_provider=advisor_history_provider,
                    )
                )
                continue

            if agent_type == "mock_evaluator":
                post_advisor_agents.append(
                    self._build_analysis_agent(
                        spec,
                        exchange,
                        news_generator=news_generator,
                        advisor_history_provider=advisor_history_provider,
                    )
                )
                continue

            raise ValueError(f"Unsupported agent type: {spec.type}")

        return {
            "registered_trace_agents": registered_trace_agents,
            "pre_advisor_agents": pre_advisor_agents,
            "post_advisor_agents": post_advisor_agents,
            "portfolio_agent_ids": portfolio_agent_ids,
        }

    def _build_trading_agent(
        self,
        spec: AgentSpec,
        exchange: Exchange,
        news_generator: NewsGenerator | None,
    ) -> Any:
        params = dict(spec.params)
        agent_type = spec.type.lower()
        if agent_type == "market_maker":
            target_position = int(params.get("target_position", 50))
            params.setdefault("initial_position_per_symbol", target_position)
            return MarketMakerAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                spread_bps=float(params.get("spread_bps", 20.0)),
                order_size=int(params.get("order_size", 5)),
                target_position=target_position,
            )
        if agent_type == "momentum":
            params.setdefault("initial_position_per_symbol", 30)
            return MomentumAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                lookback_period=int(params.get("lookback_period", 5)),
                momentum_threshold=float(params.get("momentum_threshold", 0.01)),
                order_size=int(params.get("order_size", 10)),
            )
        if agent_type == "random":
            return RandomAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                trade_prob=float(params.get("trade_prob", 0.1)),
                max_quantity=int(params.get("max_quantity", 10)),
            )
        if agent_type == "mock_strategy":
            return MockStrategyAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                news_generator=news_generator,
                allow_live_trading=bool(params.get("allow_live_trading", True)),
                order_size=int(params.get("order_size", 5)),
                lookback_period=int(params.get("lookback_period", 3)),
                momentum_threshold=float(params.get("momentum_threshold", 0.01)),
            )
        raise ValueError(f"Unsupported trading agent type: {spec.type}")

    def _build_analysis_agent(
        self,
        spec: AgentSpec,
        exchange: Exchange,
        *,
        news_generator: NewsGenerator | None,
        advisor_history_provider: Any,
    ) -> Any:
        params = dict(spec.params)
        agent_type = spec.type.lower()
        if agent_type == "bull":
            return BullAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                news_generator=news_generator,
            )
        if agent_type == "bear":
            return BearAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                news_generator=news_generator,
            )
        if agent_type == "mock_evaluator":
            return MockEvaluatorAgent(
                agent_id=spec.agent_id,
                exchange=exchange,
                symbols=self.config.symbols,
                advisor_history_provider=advisor_history_provider,
                evaluation_lag=int(params.get("evaluation_lag", 2)),
            )
        raise ValueError(f"Unsupported analysis agent type: {spec.type}")

    def _register_llm_agents(
        self,
        *,
        sim: Simulation,
        exchange: Exchange,
        news_generator: NewsGenerator | None,
        trace_agents: List[Any],
        pre_advisor_agents: List[Any],
        post_advisor_agents: List[Any],
        portfolio_agent_ids: List[str],
        advisor_history_provider: Any,
    ) -> None:
        llm_config = LLMConfig.from_env()
        if not llm_config.is_configured():
            if self.config.llm.fallback_mode != "mock":
                raise ValueError("LLM experiment requested but LLM environment is not configured")
            mock_strategy = MockStrategyAgent(
                agent_id="strategy-agent-1",
                exchange=exchange,
                symbols=self.config.symbols,
                news_generator=news_generator,
                allow_live_trading=self.config.llm.llm_allow_live_trading,
                order_size=5,
                lookback_period=3,
                momentum_threshold=0.01,
            )
            sim.register_agent(mock_strategy, agentId="strategy-agent-1")
            trace_agents.append(mock_strategy)
            portfolio_agent_ids.append("strategy-agent-1")
            if self.config.llm.enable_evaluator_agent:
                post_advisor_agents.append(
                    MockEvaluatorAgent(
                        agent_id="evaluator-agent-1",
                        exchange=exchange,
                        symbols=self.config.symbols,
                        advisor_history_provider=advisor_history_provider,
                        evaluation_lag=2,
                    )
                )
            return

        strategy_tools = create_all_tools(
            exchange=exchange,
            news_generator=news_generator,
            memory_store=None,
            agent_id="strategy-agent-1",
        )
        strategy_agent = StrategyAgent(
            agent_id="strategy-agent-1",
            exchange=exchange,
            symbols=self.config.symbols,
            tools=strategy_tools,
            llm_config=llm_config,
            max_tool_calls=self.config.llm.llm_max_tool_calls,
            allow_live_trading=self.config.llm.llm_allow_live_trading,
        )
        sim.register_agent(strategy_agent, agentId="strategy-agent-1")
        trace_agents.append(strategy_agent)
        portfolio_agent_ids.append("strategy-agent-1")

        if self.config.llm.enable_news_agent and news_generator is not None:
            news_agent = NewsAgent(
                agent_id="news-agent-1",
                exchange=exchange,
                symbols=self.config.symbols,
                tools=create_all_tools(
                    exchange=exchange,
                    news_generator=news_generator,
                    memory_store=None,
                    agent_id="news-agent-1",
                ),
                news_generator=news_generator,
                llm_config=llm_config,
                max_tool_calls=self.config.llm.llm_max_tool_calls,
            )
            pre_advisor_agents.append(news_agent)

        if self.config.llm.enable_evaluator_agent:
            evaluator_agent = EvaluatorAgent(
                agent_id="evaluator-agent-1",
                exchange=exchange,
                symbols=self.config.symbols,
                tools=create_all_tools(
                    exchange=exchange,
                    news_generator=news_generator,
                    memory_store=None,
                    agent_id="evaluator-agent-1",
                ),
                llm_config=llm_config,
                max_tool_calls=self.config.llm.llm_max_tool_calls,
            )
            post_advisor_agents.append(evaluator_agent)

    def _extract_agent_traces(self, agents: List[Any], current_step: int) -> List[Dict[str, Any]]:
        traces: List[Dict[str, Any]] = []
        for agent in agents:
            trace_getter = getattr(agent, "get_last_trace", None)
            if not callable(trace_getter):
                continue
            trace = trace_getter() or {}
            if not trace:
                continue
            traces.append(
                {
                    "tick": current_step,
                    "trace_step": trace.get("step"),
                    "agent_id": trace.get("agent_id") or getattr(agent, "agent_id", ""),
                    "agent_type": agent.__class__.__name__,
                    "final_action": trace.get("final_action"),
                    "final_response": trace.get("final_response"),
                    "errors": trace.get("errors", []),
                    "parsed_action": trace.get("parsed_action"),
                    "observation": trace.get("observation", {}),
                }
            )
        return traces

    def _extract_advisor_cards(self, agents: List[Any]) -> List[Dict[str, Any]]:
        cards: List[Dict[str, Any]] = []
        for agent in agents:
            getter = getattr(agent, "get_latest_cards", None)
            if not callable(getter):
                continue
            cards.extend(dict(card) for card in getter() or [])
        return cards

    def _append_history(
        self,
        history: List[Dict[str, Any]],
        current_items: List[Dict[str, Any]],
        *,
        limit: int,
        keys: Tuple[str, ...] = ("agent_id", "trace_step", "final_action", "final_response"),
    ) -> List[Dict[str, Any]]:
        next_history = list(history)
        seen = {tuple(item.get(key) for key in keys) for item in next_history}
        for item in current_items:
            item_key = tuple(item.get(key) for key in keys)
            if item_key in seen:
                continue
            next_history.append(dict(item))
            seen.add(item_key)
        return next_history[-limit:]

    def _collect_depths(self, exchange: Exchange) -> Dict[str, float]:
        depths: Dict[str, float] = {}
        for symbol in self.config.symbols:
            try:
                market = exchange.get_market_data(symbol)
            except Exception:
                continue
            depth = 0.0
            for level in (market.get("bids") or [])[:5]:
                depth += self._extract_level_quantity(level)
            for level in (market.get("asks") or [])[:5]:
                depth += self._extract_level_quantity(level)
            depths[symbol] = round(depth, 4)
        return depths

    @staticmethod
    def _extract_level_quantity(level: Any) -> float:
        if isinstance(level, (list, tuple)) and len(level) >= 2:
            return float(level[1] or 0.0)
        if isinstance(level, dict):
            return float(level.get("quantity", 0.0) or 0.0)
        return 0.0

    @staticmethod
    def _filter_agent_values(
        agent_values: Dict[str, Any],
        portfolio_agent_ids: List[str],
    ) -> Dict[str, Any]:
        if not portfolio_agent_ids:
            return dict(agent_values or {})
        allowed = set(portfolio_agent_ids)
        return {
            agent_id: value
            for agent_id, value in (agent_values or {}).items()
            if agent_id in allowed
        }

    def _write_result(self, result: Dict[str, Any]) -> Path:
        output_path = self.config.resolved_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return output_path
