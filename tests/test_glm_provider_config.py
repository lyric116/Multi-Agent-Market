from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path


def load_llm_factory():
    spec = importlib.util.spec_from_file_location(
        "llm_factory_test_module",
        Path("src/agents/llm_factory.py"),
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class GlmProviderConfigTests(unittest.TestCase):
    def test_glm_family_keeps_provider_specific_identity(self) -> None:
        module = load_llm_factory()
        self.assertEqual(module._normalize_provider("glm"), "glm")
        self.assertEqual(module._normalize_provider("zhipu"), "zhipu")
        self.assertEqual(module._normalize_provider("bigmodel"), "bigmodel")

    def test_glm_uses_provider_specific_defaults_and_api_key_env(self) -> None:
        module = load_llm_factory()
        original_glm_key = os.environ.get("GLM_API_KEY")
        original_openai_key = os.environ.get("OPENAI_API_KEY")
        try:
            os.environ["GLM_API_KEY"] = "glm-secret"
            os.environ["OPENAI_API_KEY"] = "openai-secret"
            cfg = module.LLMConfig.from_env(provider="glm")
            self.assertEqual(cfg.provider, "glm")
            self.assertEqual(cfg.model_name, "glm-4.5-flash")
            self.assertEqual(cfg.api_key_env, "GLM_API_KEY")
            self.assertEqual(cfg.api_key, "glm-secret")
        finally:
            if original_glm_key is None:
                os.environ.pop("GLM_API_KEY", None)
            else:
                os.environ["GLM_API_KEY"] = original_glm_key
            if original_openai_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = original_openai_key

    def test_chat_completion_endpoint_is_normalized_to_base_url(self) -> None:
        module = load_llm_factory()
        original = os.environ.get("LLM_BASE_URL")
        try:
            os.environ["LLM_BASE_URL"] = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
            cfg = module.LLMConfig.from_env(provider="glm")
            self.assertEqual(cfg.provider, "glm")
            self.assertEqual(cfg.base_url, "https://open.bigmodel.cn/api/paas/v4")
        finally:
            if original is None:
                os.environ.pop("LLM_BASE_URL", None)
            else:
                os.environ["LLM_BASE_URL"] = original

    def test_openai_chat_builder_applies_timeout_and_retry_defaults(self) -> None:
        module = load_llm_factory()

        class FakeChatOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_langchain_openai = types.ModuleType("langchain_openai")
        fake_langchain_openai.ChatOpenAI = FakeChatOpenAI

        original_timeout = os.environ.get("LLM_REQUEST_TIMEOUT")
        original_retries = os.environ.get("LLM_MAX_RETRIES")
        original_client_retries = os.environ.get("LLM_CLIENT_MAX_RETRIES")
        try:
            os.environ["LLM_REQUEST_TIMEOUT"] = "12"
            os.environ["LLM_MAX_RETRIES"] = "2"
            os.environ["LLM_CLIENT_MAX_RETRIES"] = "3"
            with unittest.mock.patch.dict(
                sys.modules, {"langchain_openai": fake_langchain_openai}
            ):
                model = module._build_openai_chat(
                    module.LLMConfig(
                        provider="openai_compatible",
                        model_name="glm-4.7-flash",
                        api_key="test-key",
                        base_url="https://example.com/v1",
                    )
                )

            self.assertEqual(model.kwargs["timeout"], 12.0)
            self.assertEqual(model.kwargs["max_retries"], 3)
            self.assertEqual(module.get_llm_invoke_max_retries(), 2)
        finally:
            if original_timeout is None:
                os.environ.pop("LLM_REQUEST_TIMEOUT", None)
            else:
                os.environ["LLM_REQUEST_TIMEOUT"] = original_timeout
            if original_retries is None:
                os.environ.pop("LLM_MAX_RETRIES", None)
            else:
                os.environ["LLM_MAX_RETRIES"] = original_retries
            if original_client_retries is None:
                os.environ.pop("LLM_CLIENT_MAX_RETRIES", None)
            else:
                os.environ["LLM_CLIENT_MAX_RETRIES"] = original_client_retries

    def test_openai_chat_builder_defaults_to_zero_client_retries(self) -> None:
        module = load_llm_factory()

        class FakeChatOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_langchain_openai = types.ModuleType("langchain_openai")
        fake_langchain_openai.ChatOpenAI = FakeChatOpenAI

        original_timeout = os.environ.get("LLM_REQUEST_TIMEOUT")
        original_retries = os.environ.get("LLM_MAX_RETRIES")
        original_client_retries = os.environ.get("LLM_CLIENT_MAX_RETRIES")
        try:
            os.environ.pop("LLM_REQUEST_TIMEOUT", None)
            os.environ.pop("LLM_MAX_RETRIES", None)
            os.environ.pop("LLM_CLIENT_MAX_RETRIES", None)
            with unittest.mock.patch.dict(
                sys.modules, {"langchain_openai": fake_langchain_openai}
            ):
                model = module._build_openai_chat(
                    module.LLMConfig(
                        provider="openai_compatible",
                        model_name="glm-4.7-flash",
                        api_key="test-key",
                    )
                )

            self.assertEqual(model.kwargs["timeout"], 30.0)
            self.assertEqual(model.kwargs["max_retries"], 0)
            self.assertEqual(module.get_llm_invoke_max_retries(), 1)
        finally:
            if original_timeout is None:
                os.environ.pop("LLM_REQUEST_TIMEOUT", None)
            else:
                os.environ["LLM_REQUEST_TIMEOUT"] = original_timeout
            if original_retries is None:
                os.environ.pop("LLM_MAX_RETRIES", None)
            else:
                os.environ["LLM_MAX_RETRIES"] = original_retries
            if original_client_retries is None:
                os.environ.pop("LLM_CLIENT_MAX_RETRIES", None)
            else:
                os.environ["LLM_CLIENT_MAX_RETRIES"] = original_client_retries


if __name__ == "__main__":
    unittest.main()
