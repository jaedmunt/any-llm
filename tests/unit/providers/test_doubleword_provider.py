from unittest.mock import AsyncMock, patch

import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class

DoublewordProvider = get_registry_provider_class("doubleword")


def test_provider_metadata() -> None:
    provider = DoublewordProvider(api_key="test-api-key")
    assert provider.PROVIDER_NAME == "doubleword"
    assert provider.API_BASE == "https://api.doubleword.ai/v1"
    assert provider.ENV_API_KEY_NAME == "DOUBLEWORD_API_KEY"
    assert provider.ENV_API_BASE_NAME == "DOUBLEWORD_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://docs.doubleword.ai"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOUBLEWORD_API_KEY", raising=False)
    with pytest.raises(MissingApiKeyError):
        DoublewordProvider()


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "env-key")
    provider = DoublewordProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOUBLEWORD_API_KEY", "env-key")
    provider = DoublewordProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOUBLEWORD_API_BASE", "https://proxy.internal/v1")
    provider = DoublewordProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) == "https://proxy.internal/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://proxy.internal/v1"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DOUBLEWORD_API_BASE", raising=False)
    provider = DoublewordProvider(api_key="test-api-key")
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "https://api.doubleword.ai/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOUBLEWORD_API_BASE", "https://proxy.internal/v1")
    provider = DoublewordProvider(api_key="test-api-key", api_base="https://explicit.example/v1")
    assert provider._resolve_api_base("https://explicit.example/v1") == "https://explicit.example/v1"
    assert str(provider.client.base_url).rstrip("/") == "https://explicit.example/v1"


def test_capability_flags() -> None:
    assert DoublewordProvider.SUPPORTS_COMPLETION
    assert DoublewordProvider.SUPPORTS_COMPLETION_STREAMING
    assert DoublewordProvider.SUPPORTS_COMPLETION_REASONING
    assert DoublewordProvider.SUPPORTS_COMPLETION_IMAGE
    assert DoublewordProvider.SUPPORTS_EMBEDDING
    assert DoublewordProvider.SUPPORTS_LIST_MODELS
    assert DoublewordProvider.SUPPORTS_RESPONSES
    assert not DoublewordProvider.SUPPORTS_COMPLETION_N
    assert not DoublewordProvider.SUPPORTS_COMPLETION_PDF
    assert not DoublewordProvider.SUPPORTS_MODERATION
    assert not DoublewordProvider.SUPPORTS_BATCH
    assert not DoublewordProvider.SUPPORTS_IMAGE_GENERATION
    assert not DoublewordProvider.SUPPORTS_RERANK


@pytest.mark.asyncio
async def test_completion_refuses_more_than_one_choice() -> None:
    # Doubleword answers n=2 with 400 unsupported_parameter.
    provider = DoublewordProvider(api_key="test-api-key")
    with (
        patch.object(provider, "_acompletion", new=AsyncMock()) as mock_ac,
        pytest.raises(UnsupportedParameterError, match="'n' is not supported for doubleword"),
    ):
        await provider.acompletion(
            model="deepseek-ai/DeepSeek-V4.1-Flash", messages=[{"role": "user", "content": "Hi"}], n=2
        )

    mock_ac.assert_not_called()


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("doubleword") is not None
    assert AnyLLM.get_provider_class("doubleword") is DoublewordProvider
    assert "doubleword" in AnyLLM.get_supported_providers()
    assert "doubleword" in AnyLLM.get_registry_provider_names()
    assert LLMProvider("doubleword") == "doubleword"
