from __future__ import annotations

import types
import unittest
from unittest.mock import patch

from tests._dependency_stubs import install

install()

from src.agents.ReActAgents import AdvisorAgent
from src.agents.advisor_metrics import build_indicator_snapshot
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
    exchange.register_agent("mom-1")
    exchange.position_records["mm-1"]["AAPL"] = 80
    exchange.position_records["mom-1"]["AAPL"] = 20
    exchange.update_price("AAPL", 102.0)
    return exchange


class Step10AdvisorMetricsTests(unittest.TestCase):
    def test_build_indicator_snapshot_returns_structured_metrics(self) -> None:
        recent_trades = [
            types.SimpleNamespace(price=100.5, quantity=8, buyer_id="mm-1", seller_id="mom-1"),
            types.SimpleNamespace(price=101.0, quantity=12, buyer_id="mm-1", seller_id="mom-1"),
            types.SimpleNamespace(price=102.0, quantity=18, buyer_id="mom-1", seller_id="mm-1"),
        ]
        recent_traces = [
            {
                "agent_type": "StrategyAgent",
                "final_action": "submit_order",
                "parsed_action": {"side": "buy"},
            },
            {
                "agent_type": "RiskAgent",
                "final_action": "risk_reject",
                "observation": {"symbol": "AAPL"},
            },
        ]
        account_snapshots = {
            "mm-1": {
                "cash": 50_000.0,
                "positions": {"AAPL": 80},
                "portfolio_value": 58_160.0,
            },
            "mom-1": {
                "cash": 48_000.0,
                "positions": {"AAPL": 20},
                "portfolio_value": 50_040.0,
            },
        }

        snapshot = build_indicator_snapshot(
            symbol="AAPL",
            market={
                "last_price": 102.0,
                "mid_price": 102.1,
                "spread": 0.2,
                "bids": [(101.9, 30), (101.8, 20)],
                "asks": [(102.1, 25), (102.2, 20)],
            },
            price_history=[100.0, 101.0, 102.5, 103.0, 102.1],
            spread_history=[0.08, 0.1, 0.12, 0.2],
            recent_trades=recent_trades,
            recent_news=[
                {
                    "symbol": "AAPL",
                    "step": 5,
                    "news": "AAPL 大涨 3.1%，机构资金大幅流入",
                    "change_pct": 3.1,
                }
            ],
            recent_traces=recent_traces,
            account_snapshots=account_snapshots,
            current_step=5,
        )

        self.assertEqual(set(snapshot.keys()), {"market", "technical", "agent_behavior", "risk", "news"})
        self.assertAlmostEqual(snapshot["market"]["current_price"], 102.1)
        self.assertGreater(snapshot["market"]["order_book_depth"], 0)
        self.assertIsNotNone(snapshot["technical"]["short_ma"])
        self.assertGreaterEqual(snapshot["technical"]["rsi"], 0.0)
        self.assertLessEqual(snapshot["technical"]["rsi"], 100.0)
        self.assertEqual(snapshot["agent_behavior"]["buy_agent_count"], 1)
        self.assertEqual(snapshot["agent_behavior"]["risk_reject_count"], 1)
        self.assertGreaterEqual(snapshot["risk"]["cash_ratio"], 0.0)
        self.assertLessEqual(snapshot["risk"]["cash_ratio"], 1.0)
        self.assertGreaterEqual(snapshot["news"]["news_decay"], 0.0)
        self.assertLessEqual(snapshot["news"]["news_decay"], 1.0)

    def test_build_indicator_snapshot_handles_missing_data_safely(self) -> None:
        snapshot = build_indicator_snapshot(
            symbol="AAPL",
            market={},
            price_history=[],
            spread_history=[],
            recent_trades=[],
            recent_news=[],
            recent_traces=[],
            account_snapshots={},
            current_step=1,
        )

        self.assertIsNone(snapshot["market"]["current_price"])
        self.assertEqual(snapshot["market"]["volume"], 0)
        self.assertIsNone(snapshot["technical"]["short_ma"])
        self.assertIsNone(snapshot["technical"]["rsi"])
        self.assertEqual(snapshot["risk"]["position_concentration"], 0.0)
        self.assertEqual(snapshot["risk"]["cash_ratio"], 1.0)
        self.assertFalse(snapshot["risk"]["risk_triggered"])
        self.assertEqual(snapshot["news"]["news_sentiment"], "neutral")

    def test_advisor_agent_consumes_indicator_snapshot(self) -> None:
        exchange = build_exchange()
        agent = AdvisorAgent(
            agent_id="advisor-1",
            exchange=exchange,
            symbols=["AAPL"],
            news_generator=FakeNewsGenerator(),
            trace_provider=lambda: [],
        )
        exchange.update_price("AAPL", 100.0)

        fake_snapshot = {
            "market": {
                "current_price": 100.0,
                "recent_return": -0.05,
                "volatility": 0.01,
                "volume": 10,
                "spread": 0.1,
                "spread_ratio": 0.001,
                "order_book_depth": 50,
                "recent_trade_direction": "down",
                "price_samples": 5,
                "spread_samples": 3,
            },
            "technical": {
                "short_ma": 101.0,
                "long_ma": 102.0,
                "momentum": -0.05,
                "rsi": 35.0,
                "breakout_signal": "down_breakdown",
                "drawdown": 0.08,
                "range_ratio": 0.03,
            },
            "agent_behavior": {
                "buy_agent_count": 0,
                "sell_agent_count": 1,
                "hold_agent_count": 0,
                "llm_last_action": "hold",
                "rule_last_action": "risk_pass",
                "market_maker_spread_widening": False,
                "risk_reject_count": 0,
            },
            "risk": {
                "max_drawdown": 0.08,
                "position_concentration": 0.2,
                "cash_ratio": 0.7,
                "high_volatility": False,
                "abnormal_trade_flag": False,
                "risk_triggered": False,
            },
            "news": {
                "news_sentiment": "neutral",
                "news_intensity": 0.0,
                "news_type": "none",
                "news_decay": 0.0,
                "news_price_alignment": "mixed",
            },
        }

        with patch("src.agents.ReActAgents.build_indicator_snapshot", return_value=fake_snapshot) as patched:
            agent.step()

        self.assertTrue(patched.called)
        card = agent.get_latest_cards()[0]
        self.assertEqual(card["action"], "减仓")
        self.assertEqual(card["indicators"]["technical"]["breakout_signal"], "down_breakdown")


if __name__ == "__main__":
    unittest.main()
