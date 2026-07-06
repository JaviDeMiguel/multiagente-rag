"""Tests de la fábrica de proveedores de LLM."""

import pytest

from app.config import Settings
from app.llm.fake import ScriptedFakeChatModel
from app.llm.provider import ProviderConfigurationError, build_chat_model


def test_proveedor_fake_por_defecto():
    model = build_chat_model(Settings(llm_provider="fake"))
    assert isinstance(model, ScriptedFakeChatModel)


def test_anthropic_sin_clave_lanza_error():
    with pytest.raises(ProviderConfigurationError):
        build_chat_model(Settings(llm_provider="anthropic", anthropic_api_key=None))


def test_openai_sin_clave_lanza_error():
    with pytest.raises(ProviderConfigurationError):
        build_chat_model(Settings(llm_provider="openai", openai_api_key=None))
