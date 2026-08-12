"""One place that knows how to talk to the model.

Every agent asks for a *typed* result: the model is bound to a Pydantic schema,
so a malformed response is caught at this boundary instead of propagating three
stages downstream as a confusing failure.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import AzureChatOpenAI
from loguru import logger
from pydantic import BaseModel

from app import config

T = TypeVar("T", bound=BaseModel)


class LLMNotConfiguredError(RuntimeError):
    """No credentials. Said plainly, because it is the likeliest setup failure."""


#: Set once a deployment tells us it will not accept a temperature. Reasoning
#: models accept only their own default, and which deployment is which is not
#: knowable from configuration — so we find out from the API and stop sending
#: it, rather than making every user discover the 400 for themselves.
_temperature_rejected = False


@lru_cache(maxsize=1)
def get_llm() -> AzureChatOpenAI:
    ready, reason = config.llm_configured()
    if not ready:
        raise LLMNotConfiguredError(reason)
    options = {}
    if config.LLM_TEMPERATURE is not None and not _temperature_rejected:
        options["temperature"] = config.LLM_TEMPERATURE

    return AzureChatOpenAI(
        azure_deployment=config.AZURE_OPENAI_DEPLOYMENT,
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        timeout=120,
        max_retries=2,
        **options,
    )


def _invoke(system: str, user: str, schema: type[T]) -> T:
    model = get_llm().with_structured_output(schema)
    result = model.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    if not isinstance(result, schema):  # defensive: providers do drift
        result = schema.model_validate(result)
    return result


def ask(system: str, user: str, schema: type[T]) -> T:
    """Run one typed completion."""
    global _temperature_rejected
    logger.debug(f"LLM call -> {schema.__name__}")
    try:
        return _invoke(system, user, schema)
    except Exception as exc:
        rejected = "temperature" in str(exc) and "unsupported" in str(exc).lower()
        if not rejected or _temperature_rejected:
            raise
        logger.warning(
            f"Deployment '{config.AZURE_OPENAI_DEPLOYMENT}' rejects a custom "
            "temperature; retrying without it and omitting it from now on."
        )
        _temperature_rejected = True
        get_llm.cache_clear()
        return _invoke(system, user, schema)
