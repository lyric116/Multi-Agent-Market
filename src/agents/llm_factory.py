"""
LLM provider factory for ReAct agents.

将具体模型提供方的初始化逻辑从 Agent 中拆出，便于统一配置与扩展。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

ProviderBuilder = Callable[["LLMConfig"], Any]

_PROVIDER_ALIASES = {
    "generic_openai": "openai_compatible",
    "glm": "openai_compatible",
    "zhipu": "openai_compatible",
    "bigmodel": "openai_compatible",
}

_PROVIDER_DEFAULTS: Dict[str, Dict[str, str]] = {
    "minimax": {
        "model_name": "abab6.5-chat",
        "api_key_env": "MINIMAX_API_KEY",
    },
    "openai": {
        "model_name": "gpt-4.1-mini",
        "api_key_env": "OPENAI_API_KEY",
    },
    "openai_compatible": {
        "model_name": "gpt-4.1-mini",
        "api_key_env": "OPENAI_API_KEY",
    },
    "deepseek": {
        "model_name": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "qwen": {
        "model_name": "qwen-plus",
        "api_key_env": "DASHSCOPE_API_KEY",
    },
    "openrouter": {
        "model_name": "openai/gpt-4.1-mini",
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "glm": {
        "model_name": "glm-4.5-flash",
        "api_key_env": "GLM_API_KEY",
    },
    "zhipu": {
        "model_name": "glm-4.5-flash",
        "api_key_env": "ZHIPU_API_KEY",
    },
    "bigmodel": {
        "model_name": "glm-4.5-flash",
        "api_key_env": "BIGMODEL_API_KEY",
    },
}

_OPENAI_STYLE_PROVIDERS = {
    "openai",
    "openai_compatible",
    "deepseek",
    "glm",
    "zhipu",
    "bigmodel",
    "qwen",
    "openrouter",
}


def _normalize_provider(provider: str) -> str:
    normalized = (provider or "minimax").strip().lower()
    return _PROVIDER_ALIASES.get(normalized, normalized)


def _coerce_float(raw: Optional[str], default: float) -> float:
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _coerce_int(raw: Optional[str], default: int) -> int:
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def get_llm_request_timeout() -> float:
    return _coerce_float(os.getenv("LLM_REQUEST_TIMEOUT"), 30.0)


def get_llm_invoke_max_retries() -> int:
    return max(0, _coerce_int(os.getenv("LLM_MAX_RETRIES"), 1))


def get_llm_client_max_retries() -> int:
    return max(0, _coerce_int(os.getenv("LLM_CLIENT_MAX_RETRIES"), 0))


def get_llm_retry_backoff_s() -> float:
    return max(0.0, _coerce_float(os.getenv("LLM_RETRY_BACKOFF_S"), 1.0))


def _normalize_openai_base_url(raw: Optional[str]) -> Optional[str]:
    if raw in (None, ""):
        return raw
    normalized = raw.rstrip("/")
    suffixes = (
        "/chat/completions",
        "/v1/chat/completions",
    )
    for suffix in suffixes:
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


@dataclass(slots=True)
class LLMConfig:
    """通用 LLM 配置。"""

    provider: str = "minimax"
    model_name: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 512
    api_key: Optional[str] = None
    api_key_env: Optional[str] = None
    base_url: Optional[str] = None
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)

    def resolved(self) -> "LLMConfig":
        """用环境变量和 provider 默认值补全配置。"""
        provider = _normalize_provider(self.provider)
        defaults = _PROVIDER_DEFAULTS.get(provider, {})

        api_key_env = (
            self.api_key_env
            or os.getenv("LLM_API_KEY_ENV")
            or defaults.get("api_key_env")
        )
        api_key = self.api_key or os.getenv("LLM_API_KEY")
        if not api_key and api_key_env:
            api_key = os.getenv(api_key_env)

        return LLMConfig(
            provider=provider,
            model_name=(
                self.model_name
                or os.getenv("LLM_MODEL_NAME")
                or defaults.get("model_name")
            ),
            temperature=_coerce_float(
                os.getenv("LLM_TEMPERATURE"), self.temperature
            ),
            max_tokens=_coerce_int(
                os.getenv("LLM_MAX_TOKENS"), self.max_tokens
            ),
            api_key=api_key,
            api_key_env=api_key_env,
            base_url=_normalize_openai_base_url(
                self.base_url or os.getenv("LLM_BASE_URL")
            ),
            extra_kwargs=dict(self.extra_kwargs),
        )

    def is_configured(self) -> bool:
        return bool(self.resolved().api_key)

    @classmethod
    def from_env(cls, provider: Optional[str] = None) -> "LLMConfig":
        return cls(provider=provider or os.getenv("LLM_PROVIDER", "minimax")).resolved()


def _require_configured_model(config: LLMConfig) -> LLMConfig:
    resolved = config.resolved()
    if not resolved.model_name:
        raise ValueError(
            f"LLM provider '{resolved.provider}' requires a model name. "
            "Set `LLM_MODEL_NAME` or pass `model_name` explicitly."
        )
    if not resolved.api_key:
        missing = resolved.api_key_env or "LLM_API_KEY"
        raise ValueError(
            f"LLM provider '{resolved.provider}' is not configured. "
            f"Missing API key env: {missing}"
        )
    return resolved


def _build_minimax(config: LLMConfig) -> Any:
    try:
        from langchain_community.chat_models.minimax import MiniMaxChat
    except ImportError as exc:
        raise ImportError(
            "Provider 'minimax' requires `langchain-community` with MiniMax support."
        ) from exc

    resolved = _require_configured_model(config)
    kwargs = {
        "model": resolved.model_name,
        "temperature": resolved.temperature,
        "max_tokens": resolved.max_tokens,
        "api_key": resolved.api_key,
    }
    kwargs.update(resolved.extra_kwargs)
    return MiniMaxChat(**kwargs)


def _build_openai_chat(config: LLMConfig) -> Any:
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        try:
            from langchain_community.chat_models.openai import ChatOpenAI
        except ImportError as exc:
            raise ImportError(
                "Provider requires `langchain-openai` (or compatible ChatOpenAI support)."
            ) from exc

    resolved = _require_configured_model(config)
    kwargs = {
        "model": resolved.model_name,
        "temperature": resolved.temperature,
        "max_tokens": resolved.max_tokens,
        "api_key": resolved.api_key,
        "timeout": get_llm_request_timeout(),
        "max_retries": get_llm_client_max_retries(),
    }
    if resolved.base_url:
        kwargs["base_url"] = resolved.base_url
    kwargs.update(resolved.extra_kwargs)
    return ChatOpenAI(**kwargs)


class ChatModelFactory:
    """可注册的 chat model 工厂。"""

    _builders: Dict[str, ProviderBuilder] = {}

    @classmethod
    def register_provider(cls, provider: str, builder: ProviderBuilder) -> None:
        cls._builders[_normalize_provider(provider)] = builder

    @classmethod
    def create(cls, config: LLMConfig) -> Any:
        resolved = config.resolved()
        builder = cls._builders.get(resolved.provider)
        if builder is None:
            supported = ", ".join(sorted(cls._builders))
            raise ValueError(
                f"Unsupported LLM provider: {resolved.provider}. "
                f"Supported providers: {supported}"
            )
        return builder(resolved)


ChatModelFactory.register_provider("minimax", _build_minimax)
for _provider in _OPENAI_STYLE_PROVIDERS:
    ChatModelFactory.register_provider(_provider, _build_openai_chat)
