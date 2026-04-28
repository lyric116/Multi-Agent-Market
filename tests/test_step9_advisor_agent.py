from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.agents.ReActAgents import AdvisorAgent
from src.market.models.exchange import Exchange


class FakeNewsGenerator:
    def __init__(self, history=None):
        self.news_history = list(history or [])

    def get_recent_news(self, n: int = 10):
        return self.news_history[-n:]


def build_exchange() -> Exchange:
    exchange = Exchange(initial_cash=100_000.0)
    exchange.add_symbol("AAPL")
    exchange.register_agent("mm-1")
    exchange.update_price("AAPL", 100.0)
    return exchange


def run_prices(agent: AdvisorAgent, exchange: Exchange, prices: list[float]) -> dict:
    for price in prices:
        exchange.update_price("AAPL", price)
        agent.step()
    return agent.get_latest_cards()[0]


class Step9AdvisorAgentTests(unittest.TestCase):
    def test_uptrend_outputs_guardrailed_bullish_view(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )

        card = run_prices(agent, exchange, [100.0, 102.0, 105.0])

        self.assertIn(card["action"], {"买入", "加仓", "观望"})
        self.assertIsNotNone(card["stop_loss"])
        self.assertIsNotNone(card["take_profit"])
        self.assertTrue(card["risk"])
        self.assertIn("模拟研究", card["disclaimer"])

    def test_moderate_uptrend_is_less_likely_to_stay_hold(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )

        card = run_prices(agent, exchange, [100.0, 101.0, 102.1])

        self.assertIn(card["action"], {"买入", "加仓"})
        self.assertGreaterEqual(card["recommended_position_pct"], 0.35)

    def test_bullish_threshold_is_tunable_per_agent(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
            bullish_trend_return_threshold=0.03,
        )

        card = run_prices(agent, exchange, [100.0, 101.0, 102.1])

        self.assertEqual(card["action"], "观望")

    def test_downtrend_mentions_rebound_risk(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )

        card = run_prices(agent, exchange, [105.0, 101.0, 96.0])

        self.assertIn(card["action"], {"减仓", "卖出", "观望"})
        self.assertIn("反弹", card["risk"])

    def test_sideways_market_prefers_hold_and_low_position(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )

        card = run_prices(agent, exchange, [100.0, 100.4, 100.1])

        self.assertEqual(card["action"], "观望")
        self.assertLessEqual(card["recommended_position_pct"], 0.15)

    def test_extreme_positive_news_adds_sentiment_risk(self) -> None:
        exchange = build_exchange()
        news_generator = FakeNewsGenerator(
            [
                {
                    "symbol": "AAPL",
                    "step": 3,
                    "news": "AAPL 大涨 4.2%，机构资金大幅流入",
                    "change_pct": 4.2,
                }
            ]
        )
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=news_generator,
            trace_provider=lambda: [],
        )

        card = run_prices(agent, exchange, [100.0, 102.0, 104.5])

        self.assertIn("情绪", card["risk"])

    def test_risk_rejections_reduce_confidence(self) -> None:
        exchange = build_exchange()
        traces = [
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
        ]
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: traces,
        )

        card = run_prices(agent, exchange, [100.0, 103.0, 106.0])

        self.assertEqual(card["action"], "观望")
        self.assertLessEqual(card["confidence"], 30)
        self.assertIn("风控", card["reason"])

    def test_two_risk_rejections_no_longer_force_hold_by_default(self) -> None:
        exchange = build_exchange()
        traces = [
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
        ]
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: traces,
        )

        card = run_prices(agent, exchange, [100.0, 101.0, 102.1])

        self.assertIn(card["action"], {"买入", "加仓"})

    def test_insufficient_data_returns_conservative_hold(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )

        exchange.update_price("AAPL", 100.0)
        agent.step()
        card = agent.get_latest_cards()[0]

        self.assertEqual(card["status"], "insufficient_data")
        self.assertEqual(card["action"], "观望")
        self.assertIn("数据不足", card["reason"])
        self.assertIsNone(card["stop_loss"])


if __name__ == "__main__":
    unittest.main()
