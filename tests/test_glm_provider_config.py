from __future__ import annotations

import importlib.util
import os
import sys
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
    def test_glm_alias_maps_to_openai_compatible(self) -> None:
        module = load_llm_factory()
        self.assertEqual(module._normalize_provider("glm"), "openai_compatible")
        self.assertEqual(module._normalize_provider("zhipu"), "openai_compatible")
        self.assertEqual(module._normalize_provider("bigmodel"), "openai_compatible")

    def test_chat_completion_endpoint_is_normalized_to_base_url(self) -> None:
        module = load_llm_factory()
        original = os.environ.get("LLM_BASE_URL")
        try:
            os.environ["LLM_BASE_URL"] = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
            cfg = module.LLMConfig.from_env(provider="glm")
            self.assertEqual(cfg.provider, "openai_compatible")
            self.assertEqual(cfg.base_url, "https://open.bigmodel.cn/api/paas/v4")
        finally:
            if original is None:
                os.environ.pop("LLM_BASE_URL", None)
            else:
                os.environ["LLM_BASE_URL"] = original


if __name__ == "__main__":
    unittest.main()
