from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List

from .BaseAgent import BaseAgent
from ..market.models.order import OrderSide, OrderType


class MockStrategyAgent(BaseAgent):
    """Heuristic strategy agent used for offline showcase and fallback runs."""

    def __init__(
        self,
        agent_id: str,
        exchange,
        symbols: List[str],
        news_generator: Any = None,
        memory_store: Any = None,
        allow_live_trading: bool = True,
        order_size: int = 5,
        lookback_period: int = 3,
        momentum_threshold: float = 0.01,
    ):
        super().__init__(agent_id, exchange, symbols, memory_store)
        self.news_generator = news_generator
        self.allow_live_trading = allow_live_trading
        self.order_size = max(1, int(order_size))
        self.lookback_period = max(2, int(lookback_period))
        self.momentum_threshold = float(momentum_threshold)
        self._price_history: Dict[str, List[float]] = defaultdict(list)
        self._last_trace: Dict[str, Any] = {}

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    def observe(self) -> Dict[str, Any]:
        market_data = {}
        for symbol in self.symbols:
            try:
                market = self.exchange.get_market_data(symbol)
            except Exception:
                market = {}
            market_data[symbol] = market

        try:
            account = self.exchange.get_account(self.agent_id)
        except Exception:
            account = {}

        recent_news = []
        if self.news_generator is not None:
            try:
                recent_news = self.news_generator.get_recent_news(max(6, len(self.symbols) * 3))
            except Exception:
                recent_news = []

        return {
            "market_data": market_data,
            "account": account,
            "recent_news": recent_news,
        }

    def step(self) -> None:
        self.step_count += 1
        observation = self.observe()
        for symbol, market in observation.get("market_data", {}).items():
            price = market.get("last_price") or market.get("mid_price")
            if price is None:
                continue
            history = self._price_history[symbol]
            history.append(float(price))
            if len(history) > self.lookback_period + 2:
                del history[:-self.lookback_period - 2]

        decision = self._build_decision(observation)
        self._record_decision(decision, observation)

    def _build_decision(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        best_symbol = None
        best_signal = 0.0
        best_market: Dict[str, Any] = {}

        for symbol, market in observation.get("market_data", {}).items():
            history = self._price_history.get(symbol, [])
            momentum = 0.0
            if len(history) >= self.lookback_period:
                base_price = history[-self.lookback_period]
                if base_price:
                    momentum = (history[-1] - base_price) / base_price
            news_bias = self._news_bias(observation.get("recent_news", []), symbol)
            combined_signal = momentum + news_bias
            if best_symbol is None or abs(combined_signal) > abs(best_signal):
                best_symbol = symbol
                best_signal = combined_signal
                best_market = market

        if best_symbol is None:
            return {
                "action": "hold",
                "symbol": None,
                "rationale": "缺少有效市场数据，保持观望。",
            }

        account = observation.get("account", {}) or {}
        position = int((account.get("positions", {}) or {}).get(best_symbol, 0) or 0)
        current_price = (
            best_market.get("best_ask")
            or best_market.get("best_bid")
            or best_market.get("last_price")
            or best_market.get("mid_price")
        )
        if current_price in (None, 0):
            return {
                "action": "hold",
                "symbol": best_symbol,
                "rationale": f"{best_symbol} 缺少可执行价格，保持观望。",
            }

        rationale_parts = []
        news_bias = self._news_bias(observation.get("recent_news", []), best_symbol)
        if news_bias > 0:
            rationale_parts.append("新闻情绪偏正面")
        elif news_bias < 0:
            rationale_parts.append("新闻情绪偏负面")
        history = self._price_history.get(best_symbol, [])
        momentum = 0.0
        if len(history) >= self.lookback_period:
            base_price = history[-self.lookback_period]
            if base_price:
                momentum = (history[-1] - base_price) / base_price
                rationale_parts.append(f"{self.lookback_period}步动量={momentum * 100:.2f}%")

        if best_signal >= self.momentum_threshold:
            return {
                "action": "buy",
                "symbol": best_symbol,
                "quantity": self.order_size,
                "price": float(best_market.get("best_ask") or current_price),
                "rationale": "；".join(rationale_parts) or "趋势改善，尝试做多。",
            }
        if best_signal <= -self.momentum_threshold and position > 0:
            return {
                "action": "sell",
                "symbol": best_symbol,
                "quantity": min(position, self.order_size),
                "price": float(best_market.get("best_bid") or current_price),
                "rationale": "；".join(rationale_parts) or "趋势转弱，降低仓位。",
            }
        if best_signal <= -self.momentum_threshold:
            return {
                "action": "hold",
                "symbol": best_symbol,
                "rationale": "偏空信号出现，但当前无仓位可减，先观望。",
            }
        return {
            "action": "hold",
            "symbol": best_symbol,
            "rationale": "趋势与新闻信号都不够强，保持观望。",
        }

    def _record_decision(self, decision: Dict[str, Any], observation: Dict[str, Any]) -> None:
        action = str(decision.get("action") or "hold")
        symbol = decision.get("symbol")
        rationale = str(decision.get("rationale") or "")

        if action == "hold" or not symbol:
            self.log(f"模拟策略观望: {rationale}", meta={"event": "decision", "action": "hold"})
            self._last_trace = {
                "step": self.step_count,
                "agent_id": self.agent_id,
                "provider": "mock",
                "model_name": "heuristic_strategy",
                "observation": observation,
                "initial_thought": rationale,
                "tool_calls": [],
                "tool_results": [],
                "errors": [],
                "final_response": rationale,
                "final_action": "hold",
            }
            return

        parsed_action = {
            "symbol": symbol,
            "side": action,
            "order_type": "limit",
            "quantity": int(decision.get("quantity", self.order_size) or self.order_size),
            "price": float(decision.get("price", 0.0) or 0.0),
        }

        if not self.allow_live_trading:
            final_response = f"建议：{action} {symbol}，理由：{rationale}"
            self.log(final_response, meta={"event": "decision", "action": "advice_only"})
            self._last_trace = {
                "step": self.step_count,
                "agent_id": self.agent_id,
                "provider": "mock",
                "model_name": "heuristic_strategy",
                "observation": observation,
                "initial_thought": final_response,
                "tool_calls": [],
                "tool_results": [],
                "errors": [],
                "final_response": final_response,
                "final_action": "advice_only",
                "parsed_action": parsed_action,
            }
            return

        try:
            order, trades = self.exchange.submit_order(
                agent_id=self.agent_id,
                symbol=symbol,
                order_type=OrderType.LIMIT,
                side=OrderSide(action),
                quantity=parsed_action["quantity"],
                price=parsed_action["price"],
            )
            final_response = f"模拟策略执行 {action} {symbol}，理由：{rationale}"
            self.log(
                final_response,
                meta={
                    "event": "order",
                    "action": "submit_order",
                    "order_id": order.order_id,
                    "symbol": symbol,
                    "side": action,
                    "quantity": parsed_action["quantity"],
                    "price": parsed_action["price"],
                    "num_trades": len(trades),
                },
            )
            self._last_trace = {
                "step": self.step_count,
                "agent_id": self.agent_id,
                "provider": "mock",
                "model_name": "heuristic_strategy",
                "observation": observation,
                "initial_thought": final_response,
                "tool_calls": [],
                "tool_results": [],
                "errors": [],
                "final_response": final_response,
                "final_action": "submit_order",
                "parsed_action": parsed_action,
            }
        except Exception as exc:
            final_response = f"模拟策略下单失败: {exc}"
            self.log(final_response, meta={"event": "order_error", "action": action})
            self._last_trace = {
                "step": self.step_count,
                "agent_id": self.agent_id,
                "provider": "mock",
                "model_name": "heuristic_strategy",
                "observation": observation,
                "initial_thought": rationale,
                "tool_calls": [],
                "tool_results": [],
                "errors": [str(exc)],
                "final_response": final_response,
                "final_action": "order_error",
                "parsed_action": parsed_action,
            }

    @staticmethod
    def _news_bias(news_items: List[Dict[str, Any]], symbol: str) -> float:
        relevant = [item for item in news_items if item.get("symbol") == symbol]
        if not relevant:
            return 0.0
        latest = relevant[-1]
        return float(latest.get("change_pct", 0.0) or 0.0) / 100.0


class _PerspectiveAgent(BaseAgent):
    stance = "neutral"
    model_name = "heuristic_view"

    def __init__(
        self,
        agent_id: str,
        exchange,
        symbols: List[str],
        news_generator: Any = None,
        memory_store: Any = None,
    ):
        super().__init__(agent_id, exchange, symbols, memory_store)
        self.news_generator = news_generator
        self._price_history: Dict[str, List[float]] = defaultdict(list)
        self._last_trace: Dict[str, Any] = {}

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    def step(self) -> None:
        self.step_count += 1
        observation = self.observe()
        symbol = self.symbols[0]
        market = observation.get("market_data", {}).get(symbol, {})
        price = market.get("last_price") or market.get("mid_price")
        if price is not None:
            history = self._price_history[symbol]
            history.append(float(price))
            if len(history) > 6:
                del history[:-6]
        response = self._build_view(symbol, market, observation.get("recent_news", []))
        self._last_trace = {
            "step": self.step_count,
            "agent_id": self.agent_id,
            "provider": "mock",
            "model_name": self.model_name,
            "observation": observation,
            "initial_thought": response,
            "tool_calls": [],
            "tool_results": [],
            "errors": [],
            "final_response": response,
            "final_action": f"{self.stance}_view",
        }
        self.log(response, meta={"event": "analysis", "stance": self.stance})

    def observe(self) -> Dict[str, Any]:
        market_data = {}
        for symbol in self.symbols:
            try:
                market = self.exchange.get_market_data(symbol)
            except Exception:
                market = {}
            market_data[symbol] = market
        recent_news = []
        if self.news_generator is not None:
            try:
                recent_news = self.news_generator.get_recent_news(max(6, len(self.symbols) * 3))
            except Exception:
                recent_news = []
        return {"market_data": market_data, "recent_news": recent_news}

    def _momentum(self, symbol: str) -> float:
        history = self._price_history.get(symbol, [])
        if len(history) < 3 or history[-3] == 0:
            return 0.0
        return (history[-1] - history[-3]) / history[-3]

    def _news_bias(self, news_items: List[Dict[str, Any]], symbol: str) -> float:
        relevant = [item for item in news_items if item.get("symbol") == symbol]
        if not relevant:
            return 0.0
        return float(relevant[-1].get("change_pct", 0.0) or 0.0) / 100.0

    def _build_view(self, symbol: str, market: Dict[str, Any], recent_news: List[Dict[str, Any]]) -> str:
        raise NotImplementedError


class BullAgent(_PerspectiveAgent):
    stance = "bull"
    model_name = "heuristic_bull"

    def _build_view(self, symbol: str, market: Dict[str, Any], recent_news: List[Dict[str, Any]]) -> str:
        momentum = self._momentum(symbol)
        news_bias = self._news_bias(recent_news, symbol)
        price = market.get("last_price") or market.get("mid_price")
        if momentum > 0.01 or news_bias > 0.01:
            return (
                f"多头观点[{symbol}]：当前价{price}，趋势回升，"
                f"动量={momentum * 100:.2f}%，新闻偏正面，支持低仓位顺势跟进。"
            )
        return (
            f"多头观点[{symbol}]：当前价{price}，主升条件尚未完全确认，"
            "但若后续突破近期区间，仍值得试探性加仓。"
        )


class BearAgent(_PerspectiveAgent):
    stance = "bear"
    model_name = "heuristic_bear"

    def _build_view(self, symbol: str, market: Dict[str, Any], recent_news: List[Dict[str, Any]]) -> str:
        momentum = self._momentum(symbol)
        news_bias = self._news_bias(recent_news, symbol)
        price = market.get("last_price") or market.get("mid_price")
        if momentum < -0.005 or news_bias < -0.005:
            return (
                f"空头观点[{symbol}]：当前价{price}，短线回撤压力明显，"
                f"动量={momentum * 100:.2f}%，新闻偏负面，应优先控制回撤。"
            )
        return (
            f"空头观点[{symbol}]：当前价{price}，虽然未出现明显下跌，"
            "但成交与消息面仍不足以支持激进追高，需要保留反方风险提示。"
        )


class MockEvaluatorAgent(BaseAgent):
    """Offline evaluator that scores earlier advisor suggestions after a short delay."""

    def __init__(
        self,
        agent_id: str,
        exchange,
        symbols: List[str],
        advisor_history_provider: Any,
        memory_store: Any = None,
        evaluation_lag: int = 2,
    ):
        super().__init__(agent_id, exchange, symbols, memory_store)
        self.advisor_history_provider = advisor_history_provider
        self.evaluation_lag = max(1, int(evaluation_lag))
        self._last_trace: Dict[str, Any] = {}

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    def step(self) -> None:
        self.step_count += 1
        observation = self.observe()
        final_action = "evaluation_pending"
        final_response = "暂无足够久的建议样本，等待后续评估。"
        cards = observation.get("advisor_history", [])
        if cards:
            latest = cards[-1]
            symbol = str(latest.get("symbol") or self.symbols[0])
            current_price = observation.get("market_prices", {}).get(symbol)
            base_price = float(latest.get("current_price", 0.0) or 0.0)
            if current_price not in (None, 0) and base_price > 0:
                change = (float(current_price) - base_price) / base_price
                final_action = "evaluation"
                verdict = "命中" if (
                    (latest.get("action") in {"买入", "加仓"} and change > 0)
                    or (latest.get("action") in {"卖出", "减仓"} and change < 0)
                    or (latest.get("action") == "观望" and abs(change) <= 0.01)
                ) else "未命中"
                final_response = (
                    f"评估[{symbol}]：{latest.get('action')} 建议经过 {self.evaluation_lag} tick "
                    f"后收益={change * 100:.2f}% ，结论={verdict}。"
                )

        self._last_trace = {
            "step": self.step_count,
            "agent_id": self.agent_id,
            "provider": "mock",
            "model_name": "heuristic_evaluator",
            "observation": observation,
            "initial_thought": final_response,
            "tool_calls": [],
            "tool_results": [],
            "errors": [],
            "final_response": final_response,
            "final_action": final_action,
        }
        self.log(final_response, meta={"event": "evaluation", "action": final_action})

    def observe(self) -> Dict[str, Any]:
        cards = list(self.advisor_history_provider() or [])
        eligible_cards = [
            card
            for card in cards
            if int(card.get("updated_step", 0) or 0) <= self.step_count - self.evaluation_lag
        ]
        prices = {}
        for symbol in self.symbols:
            try:
                market = self.exchange.get_market_data(symbol)
            except Exception:
                market = {}
            prices[symbol] = market.get("last_price") or market.get("mid_price")
        return {"advisor_history": eligible_cards[-4:], "market_prices": prices}
