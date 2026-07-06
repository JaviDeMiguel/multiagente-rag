"""Fábrica del modelo de chat según el proveedor configurado.

Devuelve siempre un `BaseChatModel` de LangChain, de forma que los nodos del
grafo son agnósticos al proveedor: funcionan igual con Anthropic, OpenAI o el
modelo fake. Esta es la única pieza que conoce los SDKs concretos.
"""

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings
from app.llm.fake import ScriptedFakeChatModel


class ProviderConfigurationError(RuntimeError):
    """Falta configuración necesaria para el proveedor solicitado."""


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Construye el chat model correspondiente a `settings.llm_provider`."""
    provider = settings.llm_provider

    if provider == "fake":
        return ScriptedFakeChatModel()

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ProviderConfigurationError(
                "Falta ANTHROPIC_API_KEY para el proveedor 'anthropic'."
            )
        # Import perezoso: solo se necesita si se usa este proveedor.
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.max_tokens,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ProviderConfigurationError(
                "Falta OPENAI_API_KEY para el proveedor 'openai'."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.max_tokens,
        )

    raise ProviderConfigurationError(f"Proveedor desconocido: {provider!r}")
