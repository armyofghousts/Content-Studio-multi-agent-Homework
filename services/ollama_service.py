"""Local Ollama access with sequential model execution."""

from __future__ import annotations

import threading
from typing import Any, TypeVar

import requests
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, ValidationError

from config import MODEL_CONTEXT_LENGTH, OLLAMA_BASE_URL
from exceptions import (
    ContextLengthError,
    MissingModelError,
    ModelRequestError,
    OllamaUnavailableError,
    StructuredOutputError,
)
from utils import extract_json_object, strip_thinking_tags

T = TypeVar("T", bound=BaseModel)

_model_lock = threading.Lock()
_loaded_model: str | None = None


def _tags_url() -> str:
    return f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"


def _generate_url() -> str:
    return f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"


def list_local_models() -> list[str]:
    try:
        response = requests.get(_tags_url(), timeout=5)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise OllamaUnavailableError(
            "Ollama is unavailable. Start Ollama and try again."
        ) from exc
    payload = response.json()
    names: list[str] = []
    for item in payload.get("models", []):
        name = item.get("name") or item.get("model")
        if name:
            names.append(name)
    return names


def check_ollama_available() -> None:
    list_local_models()


def ensure_models_available(required_models: list[str]) -> None:
    available = set(list_local_models())
    # Ollama may report names with or without the :latest tag.
    normalized = set(available)
    for name in list(available):
        if name.endswith(":latest"):
            normalized.add(name[: -len(":latest")])
    missing = [
        model
        for model in required_models
        if model not in normalized and f"{model}:latest" not in available
    ]
    if missing:
        raise MissingModelError(missing[0])


def unload_model(model_name: str) -> None:
    """Ask Ollama to unload a model so the next agent can load another one."""
    if not model_name:
        return
    try:
        requests.post(
            _generate_url(),
            json={"model": model_name, "keep_alive": 0, "prompt": ""},
            timeout=30,
        )
    except requests.RequestException:
        # Unloading is best-effort; generation can continue.
        return


def _looks_like_context_error(message: str) -> bool:
    lowered = message.lower()
    return any(
        token in lowered
        for token in (
            "context length",
            "context window",
            "too many tokens",
            "prompt is too long",
            "exceeds context",
        )
    )


def _build_llm(model_name: str, temperature: float) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=MODEL_CONTEXT_LENGTH,
        num_predict=-1,
        repeat_penalty=1.15,
        reasoning=False,
        keep_alive="2m",
    )


def invoke_structured(
    *,
    model_name: str,
    temperature: float,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
) -> T:
    """Run one structured Ollama request. Only one model call runs at a time."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return _invoke_structured_once(
                model_name=model_name,
                temperature=temperature,
                schema=schema,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                agent_name=agent_name,
            )
        except ModelRequestError as exc:
            last_error = exc
            if attempt == 2:
                raise
    raise last_error or ModelRequestError(
        f"{agent_name} model request failed.", agent=agent_name
    )


def _invoke_structured_once(
    *,
    model_name: str,
    temperature: float,
    schema: type[T],
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
) -> T:
    global _loaded_model
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    with _model_lock:
        if _loaded_model and _loaded_model != model_name:
            unload_model(_loaded_model)
        llm = _build_llm(model_name, temperature)
        try:
            structured = llm.with_structured_output(schema)
            result = structured.invoke(messages)
            _loaded_model = model_name
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except (ValidationError, StructuredOutputError, ValueError, TypeError):
            try:
                raw = llm.invoke(messages)
                _loaded_model = model_name
                content = raw.content if isinstance(raw.content, str) else str(raw.content)
                parsed = extract_json_object(strip_thinking_tags(content))
                return schema.model_validate(parsed)
            except Exception as fallback_exc:
                raise StructuredOutputError(
                    f"{agent_name} returned invalid structured output.",
                    agent=agent_name,
                ) from fallback_exc
        except Exception as exc:
            message = str(exc)
            if "not found" in message.lower() or "pull" in message.lower():
                raise MissingModelError(model_name) from exc
            if _looks_like_context_error(message):
                raise ContextLengthError(
                    f"{agent_name} exceeded the model context length.",
                    agent=agent_name,
                ) from exc
            if "connection" in message.lower() or "refused" in message.lower():
                raise OllamaUnavailableError(
                    "Ollama is unavailable. Start Ollama and try again."
                ) from exc
            raise ModelRequestError(
                f"{agent_name} model request failed: {message}",
                agent=agent_name,
            ) from exc


def invoke_text(
    *,
    model_name: str,
    temperature: float,
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
) -> str:
    """Run one plain-text Ollama request."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            return _invoke_text_once(
                model_name=model_name,
                temperature=temperature,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                agent_name=agent_name,
            )
        except ModelRequestError as exc:
            last_error = exc
            if attempt == 2:
                raise
    raise last_error or ModelRequestError(
        f"{agent_name} model request failed.", agent=agent_name
    )


def _invoke_text_once(
    *,
    model_name: str,
    temperature: float,
    system_prompt: str,
    user_prompt: str,
    agent_name: str,
) -> str:
    global _loaded_model
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    with _model_lock:
        if _loaded_model and _loaded_model != model_name:
            unload_model(_loaded_model)
        llm = _build_llm(model_name, temperature)
        try:
            raw = llm.invoke(messages)
            _loaded_model = model_name
            content = raw.content if isinstance(raw.content, str) else str(raw.content)
            return strip_thinking_tags(content)
        except Exception as exc:
            message = str(exc)
            if "not found" in message.lower():
                raise MissingModelError(model_name) from exc
            if _looks_like_context_error(message):
                raise ContextLengthError(
                    f"{agent_name} exceeded the model context length.",
                    agent=agent_name,
                ) from exc
            if "connection" in message.lower() or "refused" in message.lower():
                raise OllamaUnavailableError(
                    "Ollama is unavailable. Start Ollama and try again."
                ) from exc
            raise ModelRequestError(
                f"{agent_name} model request failed: {message}",
                agent=agent_name,
            ) from exc


def release_current_model() -> None:
    global _loaded_model
    with _model_lock:
        if _loaded_model:
            unload_model(_loaded_model)
            _loaded_model = None


def health_status() -> dict[str, Any]:
    try:
        models = list_local_models()
        return {"ollama": "available", "models": models}
    except OllamaUnavailableError as exc:
        return {"ollama": "unavailable", "error": exc.message, "models": []}
