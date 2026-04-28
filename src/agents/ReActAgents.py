"""
ReAct Agent 实现：NewsAgent、StrategyAgent、RiskAgent、EvaluatorAgent
"""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from typing import Any, Dict, List, TYPE_CHECKING

from langchain_core.messages import HumanMessage, SystemMessage

from .advisor_metrics import build_indicator_snapshot
from .BaseAgent import BaseAgent
from .ReActAgent import ReActAgent
from ..environment.event_hub import EV_ORDER_INTENT
from ..market.models.order import OrderSide, OrderType

if TYPE_CHECKING:
    from ..data.NewsGenerator import NewsGenerator
    from ..environment.event_hub import EventHub
    from ..market.models.exchange import Exchange


class NewsAgent(ReActAgent):
    """
    新闻分析 Agent

    职责：读取最近的模拟新闻，推理宏观情绪，将结论写入记忆。
    """

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        tools: List[Any],
        news_generator: "NewsGenerator",
        memory_store: Any = None,
        **kwargs: Any,
    ):
        super().__init__(agent_id, exchange, symbols, tools, memory_store, **kwargs)
        self.news_generator = news_generator

    def observe(self) -> Dict[str, Any]:
        """读取最近 20 条新闻"""
        try:
            news_list = self.news_generator.get_recent_news(20)
            news_texts = [
                f"[Step {n.get('step', '?')}] {n.get('symbol', '?')}: {n.get('news', '')} (涨跌: {n.get('change_pct', 0):.2f}%)"
                for n in news_list
            ]
            return {
                "recent_news": news_texts[-10:],  # 最近10条
                "news_count": len(news_list),
            }
        except Exception as e:
            return {"recent_news": [], "news_count": 0, "error": str(e)}

    def think(self, observation: Dict[str, Any]) -> str:
        """让 LLM 根据新闻推理宏观情绪"""
        system_prompt = (
            "你是一个专业的财经新闻分析师。你的职责是根据最近的模拟新闻，\n"
            "判断当前市场的宏观情绪（看多/看空/中性），并给出简短理由。\n"
            "新闻来自模拟数据生成器，可能包含噪声，请忽略微小幅度的波动。\n"
            "请用中文回答，格式：情绪：[看多/看空/中性]，理由：xxx"
        )
        user_prompt = "最近新闻：\n" + "\n".join(observation.get("recent_news", []))

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self._invoke_llm(messages, phase="news_think")
            self._last_messages = list(messages)
            self._last_llm_response = response
            return response.content or ""
        except Exception as e:
            self._last_messages = list(messages)
            self._last_llm_response = None
            return f"LLM error: {e}"

    def act(self, thought: str) -> None:
        """将 LLM 情绪分析结论写入记忆"""
        if not thought or thought.startswith("LLM error"):
            self.record_simple_trace(
                final_action="news_error",
                final_response=thought or "",
                thought=thought or "",
                errors=["llm_error"] if thought.startswith("LLM error") else ["empty_response"],
            )
            return
        self.log(
            f"宏观情绪分析: {thought}",
            meta={"event": "news_sentiment", "step": self.step_count},
        )
        self.record_simple_trace(
            final_action="news_sentiment",
            final_response=thought,
            thought=thought,
        )
        if self.memory_store:
            try:
                self.memory_store.append(
                    self.agent_id,
                    self.step_count,
                    f"宏观情绪分析: {thought}",
                    {"type": "sentiment", "raw": thought},
                )
            except Exception:
                pass

    def get_system_prompt(self) -> str:
        return (
            "你是一个专业的财经新闻分析师。你的职责是根据最近的模拟新闻，\n"
            "判断当前市场的宏观情绪（看多/看空/中性），并给出简短理由。\n"
            "新闻来自模拟数据生成器，请忽略微小幅度的波动，关注明显趋势。\n"
            "请用中文回答，格式：情绪：[看多/看空/中性]，理由：xxx"
        )


class StrategyAgent(ReActAgent):
    """
    量化策略 Agent

    职责：读取行情、新闻、记忆，推理生成交易信号，调用 submit_order。
    """

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        tools: List[Any],
        memory_store: Any = None,
        allow_live_trading: bool = True,
        **kwargs: Any,
    ):
        super().__init__(agent_id, exchange, symbols, tools, memory_store, **kwargs)
        self.allow_live_trading = allow_live_trading

    def observe(self) -> Dict[str, Any]:
        """收集所有股票的行情数据和账户信息"""
        result = {}
        market_tape = {}
        market_signals = {}
        for symbol in self.symbols:
            try:
                market = self.exchange.get_market_data(symbol)
                result[symbol] = market
            except Exception:
                result[symbol] = {}

            try:
                trades = self.exchange.get_trade_history(symbol=symbol)
            except Exception:
                trades = []

            recent_trades = sorted(
                trades,
                key=lambda trade: getattr(trade, "timestamp", 0.0) or 0.0,
            )[-5:]
            tape = [
                {
                    "price": getattr(trade, "price", None),
                    "quantity": getattr(trade, "quantity", None),
                    "timestamp": getattr(trade, "timestamp", None),
                }
                for trade in recent_trades
            ]
            prices = [item["price"] for item in tape if item["price"] is not None]

            signal: Dict[str, Any] = {
                "num_recent_trades": len(tape),
            }
            if len(prices) >= 2 and prices[0]:
                price_change = float(prices[-1]) - float(prices[0])
                signal["price_change"] = price_change
                signal["price_change_pct"] = price_change / float(prices[0])
                if price_change > 0:
                    signal["short_term_direction"] = "up"
                elif price_change < 0:
                    signal["short_term_direction"] = "down"
                else:
                    signal["short_term_direction"] = "flat"
            else:
                signal["short_term_direction"] = "flat"

            market_tape[symbol] = tape
            market_signals[symbol] = signal

        try:
            account = self.exchange.get_account(self.agent_id)
        except Exception:
            account = {}

        # 获取最近的记忆
        recent_mem = []
        if self.memory_store:
            try:
                recent_mem = self.memory_store.recent(self.agent_id, 5)
            except Exception:
                pass

        return {
            "market_data": result,
            "market_tape": market_tape,
            "market_signals": market_signals,
            "account": account,
            "recent_memory": recent_mem,
        }

    def think(self, observation: Dict[str, Any]) -> str:
        """让 LLM 基于行情和账户信息生成交易决策"""
        market_data_str = json.dumps(observation.get("market_data", {}), indent=2, default=str)
        market_tape_str = json.dumps(observation.get("market_tape", {}), indent=2, default=str)
        market_signals_str = json.dumps(observation.get("market_signals", {}), indent=2, default=str)
        account_str = json.dumps(observation.get("account", {}), default=str)
        memory_str = json.dumps(observation.get("recent_memory", []), default=str)

        if self.allow_live_trading:
            system_prompt = (
                "你是一个执行型量化交易策略师。你必须基于客观市场数据做出可执行决策，而不是机械观望。\n"
                "决策规则：\n"
                "1. 可以基于短线动量、盘口失衡、新闻冲击或仓位再平衡做交易，不要求必须先等到中长期趋势完全明确\n"
                "2. 如果调用研究类工具，最多使用2个；研究完成后必须二选一：调用 submit_order，或明确回复“保持观望”\n"
                "3. 单笔订单数量控制在1到20股，买入前确认现金充足，卖出前确认已有对应持仓\n"
                "4. 限价买单优先贴近 best_ask，限价卖单优先贴近 best_bid；若价差过大且没有强信号，则观望\n"
                "5. 不要为了记录总结而调用无关工具；没有清晰优势时才保持观望\n"
                "当需要下单时，必须直接调用 submit_order 工具，不要只给文字建议：\n"
                '{"name": "submit_order", "parameters": {"symbol": "AAPL", "side": "buy", "quantity": 10, "order_type": "limit", "price": 150.0}}\n'
                "不需要下单时，直接回复：保持观望\n"
                "不要输出长篇分析；如果不交易，只输出“保持观望”四个字。\n"
                "请用中文回答。"
            )
        else:
            system_prompt = (
                "你是一个严格的量化交易策略师，但当前处于只读建议模式。\n"
                "你不能真实下单，也不能调用 submit_order。\n"
                "请只基于客观市场数据给出简短建议，格式：建议：[买入/卖出/观望]，理由：xxx\n"
                "不要输出长篇分析。\n"
                "请用中文回答。"
            )
        user_prompt = (
            f"当前账户：\n{account_str}\n\n"
            f"行情数据：\n{market_data_str}\n\n"
            f"最近市场成交带：\n{market_tape_str}\n\n"
            f"短线信号摘要：\n{market_signals_str}\n\n"
            f"最近记忆：\n{memory_str}\n\n"
            "请做出交易决策。"
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self._invoke_llm(messages, phase="strategy_think")
            self._last_messages = list(messages)
            self._last_llm_response = response
            return response.content or ""
        except Exception as e:
            self._last_messages = list(messages)
            self._last_llm_response = None
            return f"LLM error: {e}"

    def act(self, thought: str) -> None:
        """解析 LLM 输出，调用 submit_order"""
        if self._extract_tool_calls(getattr(self, "_last_llm_response", None)):
            super().act(thought)
            self._postprocess_tool_trace()
            return

        if not thought:
            self.log(
                "策略决策为空，跳过下单",
                meta={"event": "decision_error", "reason": "empty_thought"},
            )
            self.record_simple_trace(
                final_action="decision_error",
                final_response="",
                thought="",
                errors=["empty_thought"],
            )
            return

        if thought.startswith("LLM error"):
            self.log(
                f"策略决策失败: {thought}",
                meta={"event": "decision_error", "reason": "llm_error"},
            )
            self.record_simple_trace(
                final_action="decision_error",
                final_response=thought,
                thought=thought,
                errors=["llm_error"],
            )
            return

        if not getattr(self, "allow_live_trading", True):
            final_action = "hold" if "观望" in thought else "advice_only"
            self.log(
                f"策略建议: {thought}",
                meta={"event": "decision", "action": final_action, "raw_thought": thought},
            )
            self.record_simple_trace(
                final_action=final_action,
                final_response=thought,
                thought=thought,
            )
            return

        text_fallback = self._classify_text_fallback(thought)
        if text_fallback is not None and text_fallback["final_action"] == "hold":
            self.log(
                f"策略决策: {text_fallback['message']}",
                meta={
                    "event": "decision",
                    "action": "hold",
                    "raw_thought": thought,
                    "fallback_mode": text_fallback["fallback_mode"],
                },
            )
            self.record_simple_trace(
                final_action="hold",
                final_response=thought,
                thought=thought,
                extra={"fallback_mode": text_fallback["fallback_mode"]},
            )
            return

        decision = self._extract_submit_order_payload(thought)
        if decision is None:
            if text_fallback is not None:
                self.log(
                    f"策略建议降级为只读输出: {text_fallback['message']}",
                    meta={
                        "event": "decision",
                        "action": "advice_only",
                        "raw_thought": thought,
                        "fallback_mode": text_fallback["fallback_mode"],
                    },
                )
                self.record_simple_trace(
                    final_action="advice_only",
                    final_response=thought,
                    thought=thought,
                    extra={
                        "fallback_mode": text_fallback["fallback_mode"],
                        "parsed_action": text_fallback.get("parsed_action"),
                    },
                )
                return
            self.log(
                "策略决策解析失败: 未找到有效的 submit_order 指令",
                meta={
                    "event": "decision_error",
                    "reason": "missing_submit_order",
                    "raw_thought": thought,
                },
            )
            self.record_simple_trace(
                final_action="decision_error",
                final_response=thought,
                thought=thought,
                errors=["missing_submit_order"],
            )
            return

        normalized, error = self._normalize_order_decision(decision)
        if error is not None:
            self.log(
                f"策略决策解析失败: {error}",
                meta={
                    "event": "decision_error",
                    "reason": error,
                    "parsed_action": decision,
                    "raw_thought": thought,
                },
            )
            self.record_simple_trace(
                final_action="decision_error",
                final_response=thought,
                thought=thought,
                errors=[error],
                extra={"parsed_action": decision},
            )
            return

        assert normalized is not None

        try:
            order, trades = self.exchange.submit_order(
                agent_id=self.agent_id,
                symbol=normalized["symbol"],
                order_type=normalized["order_type"],
                side=normalized["side"],
                quantity=normalized["quantity"],
                price=normalized["price"],
            )
            self.log(
                (
                    f"下单: {normalized['side'].value.upper()} "
                    f"{normalized['quantity']} {normalized['symbol']} "
                    f"@ {normalized['price'] if normalized['price'] is not None else 'MARKET'}"
                ),
                meta={
                    "event": "order",
                    "action": "submit_order",
                    "order_id": order.order_id,
                    "symbol": normalized["symbol"],
                    "side": normalized["side"].value,
                    "order_type": normalized["order_type"].value,
                    "quantity": normalized["quantity"],
                    "price": normalized["price"],
                    "num_trades": len(trades),
                },
            )
            self.record_simple_trace(
                final_action="submit_order",
                final_response=thought,
                thought=thought,
                extra={
                    "parsed_action": {
                        "symbol": normalized["symbol"],
                        "side": normalized["side"].value,
                        "order_type": normalized["order_type"].value,
                        "quantity": normalized["quantity"],
                        "price": normalized["price"],
                    },
                    "num_trades": len(trades),
                    "order_id": order.order_id,
                },
            )
        except Exception as e:
            self.log(
                f"下单失败: {e}",
                meta={
                    "event": "order_error",
                    "action": "submit_order",
                    "symbol": normalized["symbol"],
                    "side": normalized["side"].value,
                    "order_type": normalized["order_type"].value,
                    "quantity": normalized["quantity"],
                    "price": normalized["price"],
                },
            )
            self.record_simple_trace(
                final_action="order_error",
                final_response=thought,
                thought=thought,
                errors=[str(e)],
                extra={
                    "parsed_action": {
                        "symbol": normalized["symbol"],
                        "side": normalized["side"].value,
                        "order_type": normalized["order_type"].value,
                        "quantity": normalized["quantity"],
                        "price": normalized["price"],
                    }
                },
            )

    def _postprocess_tool_trace(self) -> None:
        trace = self.get_last_trace()
        if not trace or trace.get("final_action") != "respond":
            return

        final_response = str(trace.get("final_response") or "")
        text_fallback = self._classify_text_fallback(final_response)
        if text_fallback is None:
            return

        updated_trace = dict(trace)
        updated_trace["final_action"] = text_fallback["final_action"]
        updated_trace["fallback_mode"] = text_fallback["fallback_mode"]
        if text_fallback.get("parsed_action") is not None:
            updated_trace["parsed_action"] = text_fallback["parsed_action"]
        self._record_trace(updated_trace)

    def _extract_submit_order_payload(self, thought: str) -> Dict[str, Any] | None:
        """从文本中提取 submit_order 的参数。"""
        if "submit_order" not in thought:
            return None

        patterns = {
            "symbol": r'"symbol"\s*:\s*"([^"]+)"',
            "side": r'"side"\s*:\s*"([^"]+)"',
            "quantity": r'"quantity"\s*:\s*(-?\d+)',
            "order_type": r'"order_type"\s*:\s*"([^"]+)"',
            "price": r'"price"\s*:\s*(-?\d+(?:\.\d+)?)',
        }
        payload: Dict[str, Any] = {}
        for key, pattern in patterns.items():
            match = re.search(pattern, thought, re.DOTALL)
            if match:
                payload[key] = match.group(1)

        if not payload:
            return None
        return payload

    def _classify_text_fallback(self, thought: str) -> Dict[str, Any] | None:
        normalized = str(thought or "").strip()
        if not normalized:
            return None

        hold_markers = (
            "保持观望",
            "观望",
            "持有",
            "不操作",
            "继续观察",
            "暂不交易",
            "等待",
        )
        if any(marker in normalized for marker in hold_markers):
            return {
                "final_action": "hold",
                "fallback_mode": "plain_text_hold",
                "message": "纯文本观望/持有输出",
            }

        advice_match = re.search(r"建议\s*[:：]?\s*(买入|卖出|观望|持有|不操作)", normalized)
        if advice_match is None:
            return None

        advice = advice_match.group(1)
        if advice in {"观望", "持有", "不操作"}:
            return {
                "final_action": "hold",
                "fallback_mode": "plain_text_hold",
                "message": "建议模式中的观望/持有输出",
            }

        side = "buy" if advice == "买入" else "sell"
        return {
            "final_action": "advice_only",
            "fallback_mode": "plain_text_advice",
            "message": f"识别到纯文本{advice}建议，但未提供 submit_order 参数",
            "parsed_action": {
                "side": side,
                "action_text": advice,
            },
        }

    def _normalize_order_decision(
        self, decision: Dict[str, Any]
    ) -> tuple[Dict[str, Any] | None, str | None]:
        """校验并转换为正式的订单参数。"""
        symbol = str(decision.get("symbol", "")).strip().upper()
        if not symbol:
            return None, "missing_symbol"

        side_raw = str(decision.get("side", "")).strip().lower()
        try:
            side = OrderSide(side_raw)
        except ValueError:
            return None, f"invalid_side:{side_raw or 'empty'}"

        order_type_raw = str(decision.get("order_type", "")).strip().lower()
        try:
            order_type = OrderType(order_type_raw)
        except ValueError:
            return None, f"invalid_order_type:{order_type_raw or 'empty'}"

        quantity_raw = decision.get("quantity")
        try:
            quantity = int(quantity_raw)
        except (TypeError, ValueError):
            return None, f"invalid_quantity:{quantity_raw}"
        if quantity <= 0:
            return None, f"invalid_quantity:{quantity}"

        price = None
        if order_type == OrderType.LIMIT:
            price_raw = decision.get("price")
            try:
                price = float(price_raw)
            except (TypeError, ValueError):
                return None, f"invalid_price:{price_raw}"
            if price <= 0:
                return None, f"invalid_price:{price}"

        return {
            "symbol": symbol,
            "side": side,
            "order_type": order_type,
            "quantity": quantity,
            "price": price,
        }, None


class RiskAgent:
    """
    风控 Agent（非 LLM 决策，纯规则）

    职责：作为订单准入层，在订单进入 Exchange 之前执行同步风控。
    """

    # 风控规则常量
    MAX_POSITION_PER_SYMBOL = 200
    MAX_ORDER_QUANTITY = 100
    MAX_ORDER_VALUE = 50000.0
    MAX_PRICE_DEVIATION_RATIO = 0.2
    DEFAULT_MAX_ORDERS_PER_WINDOW = 5
    DEFAULT_ORDER_FREQ_WINDOW = 5
    ORDER_FREQUENCY_PROFILES = {
        "MarketMakerAgent": {"max_orders": 12, "window_ticks": 5},
        "MomentumAgent": {"max_orders": 6, "window_ticks": 5},
        "StrategyAgent": {"max_orders": 5, "window_ticks": 5},
        "MockStrategyAgent": {"max_orders": 6, "window_ticks": 5},
        "RandomAgent": {"max_orders": 5, "window_ticks": 5},
    }

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        tools: List[Any],
        hub: "EventHub",
        memory_store: Any = None,
    ):
        # RiskAgent 直接实现，不走 LLM
        self.agent_id = agent_id
        self.exchange = exchange
        self.symbols = symbols
        self.memory_store = memory_store
        self.step_count = 0
        self.hub = hub
        self.memory: list = []
        self._last_trace: Dict[str, Any] = {}
        self._recent_order_ticks = defaultdict(deque)
        self.exchange.set_risk_policy(self.evaluate_order_intent)
        self._intent_sid = self.hub.on(
            EV_ORDER_INTENT, self._on_order_intent, name=f"risk_intent_{agent_id}"
        )

    def step(self) -> None:
        """RiskAgent 不走 ReAct 循环，每步只记录风控状态"""
        self.step_count += 1
        # 定期输出风控报告到记忆
        self._check_all_positions()

    def log(self, message: str, meta: Any = None) -> None:
        """记录日志"""
        entry = {"step": self.step_count, "msg": message}
        if meta:
            entry["meta"] = meta
        self.memory.append(entry)
        if self.memory_store:
            try:
                self.memory_store.append(self.agent_id, self.step_count, message, meta)
            except Exception:
                pass

    def _on_order_intent(self, msg: Dict[str, Any]) -> None:
        """记录订单意图，供审计和调试。"""
        payload = msg.get("payload") or {}
        self.log(
            (
                f"收到订单意图: {payload.get('agent_id')} "
                f"{payload.get('side')} {payload.get('quantity')} "
                f"{payload.get('symbol')}"
            ),
            meta={"event": "order_intent", "payload": payload},
        )

    def _record_trace(
        self,
        *,
        final_action: str,
        final_response: str,
        observation: Dict[str, Any],
        errors: List[str] | None = None,
    ) -> None:
        self._last_trace = {
            "step": self.step_count + 1,
            "agent_id": self.agent_id,
            "observation": observation,
            "initial_thought": None,
            "tool_calls": [],
            "tool_results": [],
            "errors": errors or [],
            "final_response": final_response,
            "final_action": final_action,
        }

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    def resolve_order_frequency_limit(self, agent_id: str) -> Dict[str, Any]:
        agent_type = self.exchange.get_agent_type(agent_id) or "unknown"
        profile = self.ORDER_FREQUENCY_PROFILES.get(agent_type, {})
        return {
            "agent_type": agent_type,
            "max_orders": int(
                profile.get("max_orders", self.DEFAULT_MAX_ORDERS_PER_WINDOW)
            ),
            "window_ticks": int(
                profile.get("window_ticks", self.DEFAULT_ORDER_FREQ_WINDOW)
            ),
        }

    def evaluate_order_intent(
        self, order: Any, payload: Dict[str, Any]
    ) -> str | None:
        """检查订单是否合规，不合规则返回拒绝原因。"""
        order_id = payload.get("order_id") or getattr(order, "order_id", "?")
        agent_id = payload.get("agent_id", getattr(order, "agent_id", "?"))
        symbol = payload.get("symbol", getattr(order, "symbol", "?"))
        side = payload.get("side", getattr(getattr(order, "side", None), "value", "?"))
        quantity = int(payload.get("quantity", getattr(order, "quantity", 0)) or 0)
        price = payload.get("price", getattr(order, "price", 0))
        order_type = payload.get(
            "order_type",
            getattr(getattr(order, "order_type", None), "value", "limit"),
        )

        # 规则1：单笔数量不超过 100
        if quantity > self.MAX_ORDER_QUANTITY:
            return self._reject(
                order_id,
                agent_id,
                f"数量超限: {quantity} > {self.MAX_ORDER_QUANTITY}",
                payload,
            )

        # 规则2：单笔金额不超过 50000
        order_value = quantity * float(price or 0)
        if order_value > self.MAX_ORDER_VALUE:
            return self._reject(
                order_id,
                agent_id,
                f"单笔金额超限: {order_value:.2f} > {self.MAX_ORDER_VALUE}",
                payload,
            )

        # 规则3：空头不允许（卖出必须有持仓）
        if side == "sell":
            try:
                account = self.exchange.get_account(agent_id)
                position = account.get("positions", {}).get(symbol, 0)
                if position < quantity:
                    return self._reject(
                        order_id,
                        agent_id,
                        f"持仓不足: 持有{position}股，卖出{quantity}股",
                        payload,
                    )
            except Exception:
                return self._reject(order_id, agent_id, "持仓检查失败", payload)

        # 规则4：多头不允许保证金不足（简化版：检查现金）
        if side == "buy":
            try:
                account = self.exchange.get_account(agent_id)
                cash = account.get("cash", 0)
                cost = quantity * float(price or 0)
                if cash < cost:
                    return self._reject(
                        order_id,
                        agent_id,
                        f"现金不足: 现金{cash:.2f}，需要{cost:.2f}",
                        payload,
                    )
            except Exception:
                return self._reject(order_id, agent_id, "现金检查失败", payload)

        # 规则5：持仓集中度限制
        try:
            current_position = self.exchange.position_records.get(agent_id, {}).get(symbol, 0)
            projected_position = (
                current_position + quantity if side == "buy" else current_position - quantity
            )
            if projected_position > self.MAX_POSITION_PER_SYMBOL:
                return self._reject(
                    order_id,
                    agent_id,
                    f"持仓超限: {projected_position} > {self.MAX_POSITION_PER_SYMBOL}",
                    payload,
                )
        except Exception:
            return self._reject(order_id, agent_id, "持仓集中度检查失败", payload)

        # 规则6：价格偏离保护
        if order_type == "limit" and price:
            market = self.exchange.get_market_data(symbol)
            reference_price = market.get("mid_price") or market.get("last_price")
            if reference_price:
                deviation = abs(float(price) - float(reference_price)) / float(reference_price)
                if deviation > self.MAX_PRICE_DEVIATION_RATIO:
                    return self._reject(
                        order_id,
                        agent_id,
                        (
                            f"价格偏离过大: deviation={deviation:.2%} "
                            f"> {self.MAX_PRICE_DEVIATION_RATIO:.2%}"
                        ),
                        payload,
                    )

        # 规则7：下单频率限制
        current_tick = int(self.exchange.current_time)
        recent_ticks = self._recent_order_ticks[agent_id]
        frequency_limit = self.resolve_order_frequency_limit(agent_id)
        max_orders = int(frequency_limit["max_orders"])
        window_ticks = int(frequency_limit["window_ticks"])
        while recent_ticks and current_tick - recent_ticks[0] > window_ticks:
            recent_ticks.popleft()
        if len(recent_ticks) >= max_orders:
            return self._reject(
                order_id,
                agent_id,
                (
                    f"下单频率超限: {len(recent_ticks)} >= "
                    f"{max_orders} in {window_ticks} ticks"
                ),
                payload,
            )
        recent_ticks.append(current_tick)

        self.log(
            f"订单放行: {agent_id} {side.upper()} {quantity} {symbol}",
            meta={
                "event": "risk_pass",
                "order_id": order_id,
                "agent_id": agent_id,
            },
        )
        self._record_trace(
            final_action="risk_pass",
            final_response="approved",
            observation=dict(payload),
        )
        return None

    def _reject(
        self,
        order_id: str,
        agent_id: str,
        reason: str,
        payload: Dict[str, Any] | None = None,
    ) -> str:
        """记录拒绝原因，并返回给 Exchange 发拒单事件。"""
        self.log(
            f"风控拦截: {agent_id} 订单被拒绝，原因: {reason}",
            meta={
                "event": "risk_reject",
                "order_id": order_id,
                "agent_id": agent_id,
                "reason": reason,
            },
        )
        self._record_trace(
            final_action="risk_reject",
            final_response=reason,
            observation=dict(payload or {}),
            errors=[reason],
        )
        return reason

    def _check_all_positions(self) -> None:
        """定期检查所有 Agent 的持仓"""
        violations = []
        for agent_id in self.exchange.cash_balances:
            try:
                account = self.exchange.get_account(agent_id)
                positions = account.get("positions", {})
                for symbol, qty in positions.items():
                    if qty > self.MAX_POSITION_PER_SYMBOL:
                        violations.append(f"{agent_id} 持仓违规: {symbol}={qty}")
            except Exception:
                pass

        if violations:
            self.log(
                f"风控告警: {violations}",
                meta={"event": "risk_violation", "violations": violations},
            )


class EvaluatorAgent(ReActAgent):
    """
    绩效评估 Agent

    职责：每步汇总所有 Agent 的绩效，输出评估意见到记忆。
    """

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        tools: List[Any],
        memory_store: Any = None,
        **kwargs: Any,
    ):
        super().__init__(agent_id, exchange, symbols, tools, memory_store, **kwargs)

    def observe(self) -> Dict[str, Any]:
        """收集所有 Agent 的账户快照"""
        snapshots = {}
        for agent_id in self.exchange.cash_balances:
            try:
                account = self.exchange.get_account(agent_id)
                snapshots[agent_id] = {
                    "cash": account.get("cash", 0),
                    "positions": account.get("positions", {}),
                    "portfolio_value": account.get("portfolio_value", 0),
                }
            except Exception:
                snapshots[agent_id] = {}
        return {"agent_snapshots": snapshots}

    def think(self, observation: Dict[str, Any]) -> str:
        """让 LLM 汇总绩效并给出简短评价"""
        system_prompt = (
            "你是一个专业的基金绩效评估师。\n"
            "你的职责是汇总所有 Agent 的绩效数据，给出简短客观的评价。\n"
            "请用中文回答，格式：评估：[评价内容]，关键点：xxx"
        )
        user_prompt = (
            "各 Agent 绩效快照：\n"
            + json.dumps(observation.get("agent_snapshots", {}), indent=2, default=str)
        )

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]

        try:
            response = self._invoke_llm(messages, phase="evaluation_think")
            self._last_messages = list(messages)
            self._last_llm_response = response
            return response.content or ""
        except Exception as e:
            self._last_messages = list(messages)
            self._last_llm_response = None
            return f"LLM error: {e}"

    def act(self, thought: str) -> None:
        """将评估结果写入记忆"""
        if not thought or thought.startswith("LLM error"):
            self.record_simple_trace(
                final_action="evaluation_error",
                final_response=thought or "",
                thought=thought or "",
                errors=["llm_error"] if thought.startswith("LLM error") else ["empty_response"],
            )
            return
        self.log(
            f"绩效评估: {thought}",
            meta={"event": "evaluation", "step": self.step_count},
        )
        self.record_simple_trace(
            final_action="evaluation",
            final_response=thought,
            thought=thought,
        )
        if self.memory_store:
            try:
                self.memory_store.append(
                    self.agent_id,
                    self.step_count,
                    f"绩效评估: {thought}",
                    {"type": "evaluation", "raw": thought},
                )
            except Exception:
                pass


class AdvisorAgent(BaseAgent):
    """
    模拟投研建议 Agent

    职责：读取市场、新闻和 Agent 行为，输出保守的结构化建议卡片。
    数据不足或风控异常时优先给出观望建议，避免伪确定性。
    """

    DISCLAIMER = "仅供模拟研究，不构成实盘投资建议。"
    DEFAULT_MIN_PRICE_SAMPLES = 3
    DEFAULT_RISK_REJECT_HOLD_THRESHOLD = 3
    DEFAULT_BULLISH_TREND_RETURN_THRESHOLD = 0.02
    DEFAULT_BULLISH_MAX_VOLATILITY = 0.03
    DEFAULT_BEARISH_TREND_RETURN_THRESHOLD = -0.04
    DEFAULT_HOLD_MAX_RANGE_RATIO = 0.01
    DEFAULT_HOLD_HIGH_VOLATILITY_THRESHOLD = 0.035
    DEFAULT_BASE_HOLD_POSITION = 0.18
    DEFAULT_BULLISH_POSITION = 0.4
    DEFAULT_BEARISH_POSITION = 0.12

    def __init__(
        self,
        agent_id: str,
        exchange: "Exchange",
        symbols: List[str],
        news_generator: "NewsGenerator" | None = None,
        trace_provider: Any = None,
        memory_store: Any = None,
        *,
        min_price_samples: int = DEFAULT_MIN_PRICE_SAMPLES,
        risk_reject_hold_threshold: int = DEFAULT_RISK_REJECT_HOLD_THRESHOLD,
        bullish_trend_return_threshold: float = DEFAULT_BULLISH_TREND_RETURN_THRESHOLD,
        bullish_max_volatility: float = DEFAULT_BULLISH_MAX_VOLATILITY,
        bearish_trend_return_threshold: float = DEFAULT_BEARISH_TREND_RETURN_THRESHOLD,
        hold_max_range_ratio: float = DEFAULT_HOLD_MAX_RANGE_RATIO,
        hold_high_volatility_threshold: float = DEFAULT_HOLD_HIGH_VOLATILITY_THRESHOLD,
        base_hold_position_pct: float = DEFAULT_BASE_HOLD_POSITION,
        bullish_position_pct: float = DEFAULT_BULLISH_POSITION,
        bearish_position_pct: float = DEFAULT_BEARISH_POSITION,
    ):
        super().__init__(agent_id, exchange, symbols, memory_store)
        self.news_generator = news_generator
        self.trace_provider = trace_provider or (lambda: [])
        self._last_trace: Dict[str, Any] = {}
        self._latest_cards: List[Dict[str, Any]] = []
        self._price_history: Dict[str, List[float]] = {symbol: [] for symbol in symbols}
        self._spread_history: Dict[str, List[float]] = {symbol: [] for symbol in symbols}
        self.min_price_samples = max(2, int(min_price_samples))
        self.risk_reject_hold_threshold = max(1, int(risk_reject_hold_threshold))
        self.bullish_trend_return_threshold = float(bullish_trend_return_threshold)
        self.bullish_max_volatility = float(bullish_max_volatility)
        self.bearish_trend_return_threshold = float(bearish_trend_return_threshold)
        self.hold_max_range_ratio = float(hold_max_range_ratio)
        self.hold_high_volatility_threshold = float(hold_high_volatility_threshold)
        self.base_hold_position_pct = max(0.0, float(base_hold_position_pct))
        self.bullish_position_pct = max(0.0, float(bullish_position_pct))
        self.bearish_position_pct = max(0.0, float(bearish_position_pct))

    def get_last_trace(self) -> Dict[str, Any]:
        return dict(self._last_trace)

    def get_latest_cards(self) -> List[Dict[str, Any]]:
        return [dict(card) for card in self._latest_cards]

    def step(self) -> None:
        self.step_count += 1
        observation = self.observe()
        cards = self._build_cards(observation)
        self._latest_cards = cards
        summary = "；".join(
            f"{card['symbol']}:{card['action']}({card['confidence']}%)"
            for card in cards
        ) or "无建议"
        final_action = "advisor_cards_generated"
        if cards and all(card.get("status") == "insufficient_data" for card in cards):
            final_action = "advisor_data_insufficient"

        self.log(
            f"Advisor 建议更新: {summary}",
            meta={"event": "advisor_cards", "cards": cards},
        )
        self._last_trace = {
            "step": self.step_count,
            "agent_id": self.agent_id,
            "observation": observation,
            "initial_thought": None,
            "tool_calls": [],
            "tool_results": [],
            "errors": [],
            "final_response": summary,
            "final_action": final_action,
            "advisor_cards": cards,
        }

    def observe(self) -> Dict[str, Any]:
        market_data: Dict[str, Any] = {}
        for symbol in self.symbols:
            try:
                market = self.exchange.get_market_data(symbol)
            except Exception:
                market = {}
            market_data[symbol] = market

            price = market.get("mid_price") or market.get("last_price")
            if price is None:
                continue
            history = self._price_history.setdefault(symbol, [])
            history.append(float(price))
            if len(history) > 12:
                del history[:-12]

        recent_news = []
        if self.news_generator is not None:
            try:
                recent_news = self.news_generator.get_recent_news(max(12, len(self.symbols) * 4))
            except Exception:
                recent_news = []

        traces = list(self.trace_provider() or [])
        account_snapshots = {}
        for agent_id in self.exchange.cash_balances:
            try:
                account_snapshots[agent_id] = self.exchange.get_account(agent_id)
            except Exception:
                account_snapshots[agent_id] = {}

        return {
            "market_data": market_data,
            "recent_news": recent_news,
            "recent_traces": traces[-12:],
            "account_snapshots": account_snapshots,
        }

    def _build_cards(self, observation: Dict[str, Any]) -> List[Dict[str, Any]]:
        recent_traces = observation.get("recent_traces", [])
        return [
            self._build_symbol_card(
                symbol=symbol,
                market=observation.get("market_data", {}).get(symbol, {}),
                recent_news=[
                    news
                    for news in observation.get("recent_news", [])
                    if news.get("symbol") == symbol
                ],
                recent_traces=recent_traces,
                account_snapshots=observation.get("account_snapshots", {}),
            )
            for symbol in self.symbols
        ]

    def _build_symbol_card(
        self,
        *,
        symbol: str,
        market: Dict[str, Any],
        recent_news: List[Dict[str, Any]],
        recent_traces: List[Dict[str, Any]],
        account_snapshots: Dict[str, Any],
    ) -> Dict[str, Any]:
        spread = market.get("spread")
        if spread is not None:
            history = self._spread_history.setdefault(symbol, [])
            history.append(float(spread))
            if len(history) > 12:
                del history[:-12]

        indicators = build_indicator_snapshot(
            symbol=symbol,
            market=market,
            price_history=self._price_history.get(symbol, []),
            spread_history=self._spread_history.get(symbol, []),
            recent_trades=self.exchange.get_trade_history(symbol=symbol)[-12:],
            recent_news=recent_news,
            recent_traces=recent_traces,
            account_snapshots=account_snapshots,
            current_step=self.step_count,
        )

        market_indicators = indicators["market"]
        technical_indicators = indicators["technical"]
        behavior_indicators = indicators["agent_behavior"]
        risk_indicators = indicators["risk"]
        news_indicators = indicators["news"]

        price_value = market_indicators.get("current_price")
        price_samples = int(market_indicators.get("price_samples") or 0)
        if price_value is None or price_samples < self.min_price_samples:
            return {
                "symbol": symbol,
                "current_price": None if price_value is None else round(float(price_value), 2),
                "action": "观望",
                "time_horizon": "当前仿真周期",
                "confidence": 20,
                "recommended_position_pct": 0.0,
                "stop_loss": None,
                "take_profit": None,
                "reason": "数据不足，建议观望，等待更多价格与行为样本。",
                "risk": "在样本不足时强行判断容易放大噪声。",
                "counter_view": "若后续价格形成明确趋势，可重新评估方向。",
                "trigger": f"至少积累 {self.min_price_samples} 个以上有效价格点后再生成方向性建议。",
                "data_summary": f"价格样本={price_samples}，当前无法确认趋势。",
                "disclaimer": self.DISCLAIMER,
                "status": "insufficient_data",
                "analysis_mode": "heuristic_fallback",
                "updated_step": self.step_count,
                "indicators": indicators,
            }

        price_value = round(float(price_value), 2)
        trend_return = float(market_indicators.get("recent_return") or 0.0)
        volatility = float(market_indicators.get("volatility") or 0.0)
        spread_ratio = float(market_indicators.get("spread_ratio") or 0.0)
        range_ratio = float(technical_indicators.get("range_ratio") or 0.0)
        risk_rejects = int(behavior_indicators.get("risk_reject_count") or 0)
        buy_count = int(behavior_indicators.get("buy_agent_count") or 0)
        sell_count = int(behavior_indicators.get("sell_agent_count") or 0)
        drawdown = float(technical_indicators.get("drawdown") or 0.0)
        breakout_signal = str(technical_indicators.get("breakout_signal") or "range")
        news_sentiment = str(news_indicators.get("news_sentiment") or "neutral")
        news_intensity = float(news_indicators.get("news_intensity") or 0.0)
        news_alignment = str(news_indicators.get("news_price_alignment") or "unknown")
        news_type = str(news_indicators.get("news_type") or "none")
        news_text = str(recent_news[-1].get("news", "") or "") if recent_news else "暂无显著新闻扰动"

        action = "观望"
        confidence = 45
        recommended_position = self.base_hold_position_pct
        reason = "价格缺乏明确方向，当前以等待更清晰信号为主。"
        risk = "若区间突然突破，观望会带来踏空或延迟止损风险。"
        counter_view = "若价格和 Agent 行为同步转强，可从观望切换到低仓位试错。"
        trigger = "等待价格脱离近期区间并保持 2 个周期以上。"

        if risk_rejects >= self.risk_reject_hold_threshold:
            action = "观望"
            confidence = 28
            recommended_position = 0.05
            reason = "最近风控频繁拒单，说明市场或策略执行环境不稳定，应优先保守。"
            risk = "若后续风险快速缓解，过度保守可能错过修复行情。"
            counter_view = "若拒单明显减少且价差回归正常，可恢复趋势判断。"
            trigger = "连续两个周期无风控拒单，且价格波动恢复稳定。"
        elif (
            trend_return >= self.bullish_trend_return_threshold
            and volatility <= self.bullish_max_volatility
            and breakout_signal != "down_breakdown"
            and not risk_indicators.get("high_volatility")
        ):
            action = "加仓" if buy_count >= sell_count else "买入"
            confidence = 68
            recommended_position = self.bullish_position_pct
            reason = "近期价格持续抬升，短线趋势偏强，适合低到中等仓位顺势跟随。"
            risk = "趋势延续但情绪升温后，追高回撤风险会快速放大。"
            counter_view = "若成交跟进不足或风控开始拒单，上涨可能只是短期脉冲。"
            trigger = "价格继续维持上破结构，且 Agent 行为未转向防守。"
        elif trend_return <= self.bearish_trend_return_threshold or breakout_signal == "down_breakdown":
            action = "减仓"
            confidence = 66
            recommended_position = self.bearish_position_pct
            reason = "近期价格连续走弱，弱势结构尚未修复，更适合先降仓位。"
            risk = "下跌后随时可能出现技术性反弹，过度悲观会增加反抽损失。"
            counter_view = "若价格快速收复近期中位区间，减仓判断需要回撤重估。"
            trigger = "若价格继续走弱且卖盘占优，可继续保持防守姿态。"
        elif (
            range_ratio <= self.hold_max_range_ratio
            or volatility >= self.hold_high_volatility_threshold
            or breakout_signal == "range"
        ):
            action = "观望"
            confidence = 42
            recommended_position = min(self.base_hold_position_pct, 0.12)
            reason = "价格处于震荡或噪声主导阶段，当前不适合给出强方向判断。"
            risk = "震荡末端可能演化成突破，观望会牺牲一部分先手。"
            counter_view = "若后续出现放量突破并且风控平稳，可转向试探性建仓。"
            trigger = "等待价格突破近期高低点，并观察是否连续延续。"

        if news_sentiment == "positive" and news_intensity >= 0.025:
            if action in {"买入", "加仓"}:
                confidence = min(80, confidence + 6)
                reason = f"{reason.rstrip('。')}，同时新闻情绪偏正面，强化了当前判断。"
            elif action in {"减仓", "卖出"}:
                confidence = max(20, confidence - 8)
                counter_view = "正面新闻可能带来短线反抽，防守判断需要观察价格是否迅速修复。"
            else:
                confidence = min(80, confidence + 2)
                reason = f"{reason.rstrip('。')}，同时新闻情绪略偏正面，可关注是否出现转强确认。"
            risk = f"{risk.rstrip('。')}，同时需警惕新闻情绪过热带来的追涨风险。"
        elif news_sentiment == "negative" and news_intensity >= 0.025:
            if action in {"减仓", "卖出"}:
                confidence = min(80, confidence + 5)
                reason = f"{reason.rstrip('。')}，同时负面新闻正在压制风险偏好。"
            elif action in {"买入", "加仓"}:
                confidence = max(20, confidence - 8)
                counter_view = "负面新闻可能压制趋势延续，做多判断需要等待情绪修复。"
            else:
                confidence = min(80, confidence + 2)
                risk = f"{risk.rstrip('。')}，同时负面新闻可能放大下破风险。"
            risk = f"{risk.rstrip('。')}，同时需警惕恐慌性抛压后的技术反弹。"

        if spread_ratio >= 0.01:
            confidence = max(20, confidence - 8)
            risk = f"{risk.rstrip('。')}，当前价差偏大，执行成本可能侵蚀预期收益。"
        if risk_indicators.get("abnormal_trade_flag"):
            confidence = max(20, confidence - 5)
            risk = f"{risk.rstrip('。')}，近期成交异常放大，说明短时噪声可能增强。"

        bull_view, bear_view = self._collect_debate_views(symbol, recent_traces)
        if bull_view:
            reason = f"{reason.rstrip('。')} 多头补充：{bull_view}"
        if bear_view:
            counter_view = bear_view
        debate_summary = {
            "bull_view": bull_view,
            "bear_view": bear_view,
        }

        stop_loss, take_profit = self._build_guardrails(price_value, action)
        confidence = max(20, min(80, confidence))
        recommended_position = max(0.0, min(0.5, recommended_position))
        performance_summary = self._summarize_performance(account_snapshots)

        return {
            "symbol": symbol,
            "current_price": price_value,
            "action": action,
            "time_horizon": "当前仿真周期",
            "confidence": confidence,
            "recommended_position_pct": round(recommended_position, 2),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "reason": reason,
            "risk": risk,
            "counter_view": counter_view,
            "trigger": trigger,
            "data_summary": (
                f"市场[收益率={trend_return * 100:.2f}%，波动={volatility * 100:.2f}%，"
                f"价差比={spread_ratio * 100:.2f}%，深度={market_indicators.get('order_book_depth', 0)}] "
                f"技术[突破={breakout_signal}，回撤={drawdown * 100:.2f}%] "
                f"行为[buy={buy_count}, sell={sell_count}, reject={risk_rejects}] "
                f"风险[cash={float(risk_indicators.get('cash_ratio') or 0.0) * 100:.2f}%] "
                f"新闻[{news_type}/{news_sentiment}/{news_alignment}] "
                f"摘要={news_text}，Agent表现={performance_summary}"
            ),
            "disclaimer": self.DISCLAIMER,
            "status": "ok",
            "analysis_mode": "heuristic_fallback",
            "updated_step": self.step_count,
            "debate_summary": debate_summary,
            "indicators": indicators,
        }

    def _build_guardrails(
        self, current_price: float, action: str
    ) -> tuple[float | None, float | None]:
        if action in {"买入", "加仓"}:
            return round(current_price * 0.97, 2), round(current_price * 1.05, 2)
        if action in {"减仓", "卖出"}:
            return round(current_price * 1.03, 2), round(current_price * 0.95, 2)
        return round(current_price * 0.96, 2), round(current_price * 1.04, 2)

    def _summarize_performance(self, account_snapshots: Dict[str, Any]) -> str:
        if not account_snapshots:
            return "暂无 Agent 权益样本"
        ranked = sorted(
            (
                (
                    agent_id,
                    float((snapshot or {}).get("portfolio_value", 0.0) or 0.0),
                )
                for agent_id, snapshot in account_snapshots.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        top_agent, top_value = ranked[0]
        return f"{top_agent} 组合价值 {top_value:.2f}"

    def _collect_debate_views(
        self,
        symbol: str,
        recent_traces: List[Dict[str, Any]],
    ) -> tuple[str | None, str | None]:
        bull_view = None
        bear_view = None
        for trace in reversed(recent_traces):
            agent_type = str(trace.get("agent_type") or "")
            response = str(trace.get("final_response") or "").strip()
            if not response or symbol not in response:
                continue
            if bull_view is None and agent_type == "BullAgent":
                bull_view = response
            if bear_view is None and agent_type == "BearAgent":
                bear_view = response
            if bull_view and bear_view:
                break
        return bull_view, bear_view
