from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List

from pydantic import BaseModel, Field, field_validator


class AgentSpec(BaseModel):
    type: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)


class LLMExperimentConfig(BaseModel):
    enable_llm_agents: bool = False
    enable_news_agent: bool = True
    enable_evaluator_agent: bool = False
    llm_allow_live_trading: bool = False
    llm_max_tool_calls: int = Field(default=5, ge=1, le=10)
    fallback_mode: str = "error"


class ExperimentConfig(BaseModel):
    experiment_name: str = Field(default="baseline_experiment", min_length=1)
    symbols: List[str] = Field(default_factory=lambda: ["AAPL", "TSLA", "SPY"], min_length=1)
    data_start: str | None = None
    data_end: str | None = None
    initial_cash: float = Field(default=100_000.0, gt=0)
    steps: int = Field(default=100, ge=1)
    random_seed: int = Field(default=7, ge=0)
    enable_news: bool = True
    enable_risk: bool = True
    agents: List[AgentSpec] = Field(
        default_factory=lambda: [
            AgentSpec(
                type="market_maker",
                agent_id="mm-1",
                params={"spread_bps": 12.0, "order_size": 8, "target_position": 50},
            ),
            AgentSpec(
                type="momentum",
                agent_id="mom-1",
                params={"lookback_period": 3, "momentum_threshold": 0.005, "order_size": 12},
            ),
        ]
    )
    llm: LLMExperimentConfig = Field(default_factory=LLMExperimentConfig)
    enable_advisor_agent: bool = True
    transaction_cost_bps: float = Field(default=0.0, ge=0.0)
    slippage_bps: float = Field(default=0.0, ge=0.0)
    max_position_limit: int = Field(default=200, ge=1)
    output_path: str | None = None

    @field_validator("symbols")
    @classmethod
    def normalize_symbols(cls, value: List[str]) -> List[str]:
        normalized = [symbol.strip().upper() for symbol in value if symbol.strip()]
        if not normalized:
            raise ValueError("symbols must contain at least one non-empty ticker")
        return normalized

    @field_validator("data_start", "data_end")
    @classmethod
    def validate_dates(cls, value: str | None) -> str | None:
        if value is None:
            return value
        date.fromisoformat(value)
        return value

    @field_validator("agents")
    @classmethod
    def ensure_agents(cls, value: List[AgentSpec]) -> List[AgentSpec]:
        if not value:
            raise ValueError("agents must contain at least one agent spec")
        return value

    def resolved_output_path(self) -> Path:
        if self.output_path:
            return Path(self.output_path)
        safe_name = self.experiment_name.replace(" ", "_")
        return Path("outputs") / "experiments" / f"{safe_name}_{self.random_seed}.json"
