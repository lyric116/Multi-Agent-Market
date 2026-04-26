# 内部字段规范表

本表定义订单、成交、账户、事件在项目中的统一字段规范。

## 领域模型

| 对象 | 字段 | 类型 | 说明 |
| --- | --- | --- | --- |
| `Order` | `order_id` | `str` | 订单唯一标识 |
| `Order` | `agent_id` | `str` | 下单 Agent 标识 |
| `Order` | `symbol` | `str` | 交易标的 |
| `Order` | `order_type` | `OrderType` | 内存中统一使用 Enum |
| `Order` | `side` | `OrderSide` | 内存中统一使用 Enum |
| `Order` | `quantity` | `int` | 原始委托数量 |
| `Order` | `price` | `float \| None` | 限价单价格，市价单为 `None` |
| `Order` | `filled_quantity` | `int` | 已成交数量 |
| `Order` | `remaining_quantity` | `int` | 剩余数量，派生字段 |
| `Order` | `status` | `OrderStatus` | 订单状态 |
| `Trade` | `trade_id` | `str` | 成交唯一标识 |
| `Trade` | `buy_order_id` | `str` | 买单订单 ID |
| `Trade` | `sell_order_id` | `str` | 卖单订单 ID |
| `Trade` | `buyer_id` | `str` | 买方 Agent ID |
| `Trade` | `seller_id` | `str` | 卖方 Agent ID |
| `Trade` | `price` | `float` | 成交价 |
| `Trade` | `quantity` | `int` | 成交量 |
| `Trade` | `timestamp` | `float` | 事件时间 |

## 序列化与事件

- Python 内存对象中统一使用 `OrderType`、`OrderSide`、`OrderStatus` Enum。
- 事件流、日志、工具输出中统一使用 snake_case。
- 序列化后的 `order_type`、`side`、`status` 使用对应 Enum 的 `.value` 字符串。
- 事件 payload 中的 `agent_id`、`symbol`、`price`、`quantity` 必须与底层对象字段同名。

## 兼容策略

- 现有旧接口如 `getAgentPerformance()`、`getMarketSnapshot()` 暂时保留为兼容别名。
- 新代码统一使用：
  - `register_agent(..., agent_id=...)`
  - `unregister_agent(agent_id=...)`
  - `get_agent_performance(agent_id)`
  - `get_all_performance()`
  - `get_market_snapshot()`
