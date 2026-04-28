from __future__ import annotations

import unittest

from tests._dependency_stubs import install

install()

from src.market.models.order import Order, OrderSide, OrderType
from src.market.models.orderbook import OrderBook


class OrderBookQtyCacheTests(unittest.TestCase):
    def _make_order(
        self,
        *,
        order_id: str,
        agent_id: str,
        side: OrderSide,
        quantity: int,
        price: float,
    ) -> Order:
        return Order(
            order_id=order_id,
            agent_id=agent_id,
            symbol="AAPL",
            order_type=OrderType.LIMIT,
            side=side,
            quantity=quantity,
            price=price,
            timestamp=0,
        )

    def test_partial_fill_invalidates_cached_resting_level_quantity(self) -> None:
        book = OrderBook("AAPL")
        resting_sell = self._make_order(
            order_id="sell-1",
            agent_id="seller",
            side=OrderSide.SELL,
            quantity=10,
            price=100.0,
        )
        aggressive_buy = self._make_order(
            order_id="buy-1",
            agent_id="buyer",
            side=OrderSide.BUY,
            quantity=4,
            price=100.0,
        )

        book.add_order(resting_sell)
        self.assertEqual(book.get_depth(), ([], [(100.0, 10)]))

        book.add_order(aggressive_buy)

        bids, asks = book.get_depth()
        self.assertEqual(bids, [])
        self.assertEqual(asks, [(100.0, 6)])
        self.assertEqual(book.estimate_cost(OrderSide.BUY, 6), 600.0)
        self.assertIsNone(book.estimate_cost(OrderSide.BUY, 7))


if __name__ == "__main__":
    unittest.main()
