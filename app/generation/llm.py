import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

import groq
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base exception for LLM generation failures."""


class LLMConfigurationError(LLMError):
    """Raised when an LLM client is missing required configuration."""


class LLMProviderError(LLMError):
    """Raised when an LLM provider request fails."""


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM text generation response and token usage."""

    text: str
    provider: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    used_fallback: bool = False


class LLMClient(Protocol):
    """Protocol for text-generation LLM backends."""

    provider_name: str
    model_name: str

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        """Generate a completion given system instructions and messages."""
        ...


def _is_retryable_gemini_error(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code is None or exc.code == 429 or exc.code >= 500
    return False


def _is_retryable_groq_error(exc: Exception) -> bool:
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            OSError,
            groq.RateLimitError,
            groq.InternalServerError,
            groq.APIConnectionError,
            groq.APITimeoutError,
        ),
    ):
        return True
    if isinstance(exc, groq.APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


class GeminiLLMClient:
    """Primary grounded-generation client powered by Google Gemini."""

    provider_name = "gemini"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-2.5-flash",
        max_retries: int = 2,
        base_delay_seconds: float = 0.5,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise LLMConfigurationError("max_retries cannot be negative.")
        self.api_key = api_key
        self.model_name = model
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._client = client
        self._sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise LLMConfigurationError(
                    "GEMINI_API_KEY is required for Gemini generation."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    @staticmethod
    def _to_gemini_contents(
        messages: Sequence[Mapping[str, str]],
    ) -> list[genai_types.Content]:
        contents: list[genai_types.Content] = []
        for message in messages:
            role = "model" if message["role"] == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=role,
                    parts=[genai_types.Part.from_text(text=message["content"])],
                )
            )
        return contents

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        client = self._get_client()
        contents = self._to_gemini_contents(messages)
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
                text = (response.text or "").strip()
                if not text:
                    raise LLMProviderError("Gemini returned an empty response.")

                usage = getattr(response, "usage_metadata", None)
                return LLMResponse(
                    text=text,
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_tokens=getattr(usage, "prompt_token_count", None),
                    completion_tokens=getattr(
                        usage, "candidates_token_count", None
                    ),
                    total_tokens=getattr(usage, "total_token_count", None),
                )
            except LLMProviderError:
                raise
            except Exception as exc:
                if (
                    not _is_retryable_gemini_error(exc)
                    or attempt >= self.max_retries
                ):
                    raise LLMProviderError(
                        f"Gemini generation failed: {exc}"
                    ) from exc

                delay = self.base_delay_seconds * (2**attempt)
                logger.warning(
                    "Retrying Gemini generation after transient error.",
                    extra={
                        "attempt": attempt + 1,
                        "delay_seconds": delay,
                        "model": self.model_name,
                    },
                )
                self._sleep_fn(delay)

        raise LLMProviderError("Gemini generation exhausted retries.")


class GroqLLMClient:
    """Fallback grounded-generation client powered by Groq."""

    provider_name = "groq"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "llama-3.3-70b-versatile",
        max_retries: int = 2,
        base_delay_seconds: float = 0.5,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_retries < 0:
            raise LLMConfigurationError("max_retries cannot be negative.")
        self.api_key = api_key
        self.model_name = model
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._client = client
        self._sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise LLMConfigurationError(
                    "GROQ_API_KEY is required for Groq generation."
                )
            self._client = groq.Groq(api_key=self.api_key)
        return self._client

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        client = self._get_client()
        payload_messages = [
            {"role": "system", "content": system_prompt},
            *[
                {"role": message["role"], "content": message["content"]}
                for message in messages
            ],
        ]

        for attempt in range(self.max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model_name,
                    messages=payload_messages,
                    temperature=temperature,
                    max_tokens=max_output_tokens,
                )
                choices = getattr(response, "choices", None) or []
                content = (
                    choices[0].message.content
                    if choices and choices[0].message
                    else None
                )
                text = (content or "").strip()
                if not text:
                    raise LLMProviderError("Groq returned an empty response.")

                usage = getattr(response, "usage", None)
                return LLMResponse(
                    text=text,
                    provider=self.provider_name,
                    model=self.model_name,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    total_tokens=getattr(usage, "total_tokens", None),
                )
            except LLMProviderError:
                raise
            except Exception as exc:
                if (
                    not _is_retryable_groq_error(exc)
                    or attempt >= self.max_retries
                ):
                    raise LLMProviderError(
                        f"Groq generation failed: {exc}"
                    ) from exc

                delay = self.base_delay_seconds * (2**attempt)
                logger.warning(
                    "Retrying Groq generation after transient error.",
                    extra={
                        "attempt": attempt + 1,
                        "delay_seconds": delay,
                        "model": self.model_name,
                    },
                )
                self._sleep_fn(delay)

        raise LLMProviderError("Groq generation exhausted retries.")


class FallbackLLMClient:
    """Routes generation to primary (Gemini) and falls back to secondary (Groq)."""

    def __init__(
        self,
        *,
        primary: LLMClient,
        fallback: LLMClient | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.provider_name = primary.provider_name
        self.model_name = primary.model_name

    def generate(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, str]],
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
    ) -> LLMResponse:
        try:
            return self.primary.generate(
                system_prompt=system_prompt,
                messages=messages,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except LLMError as primary_exc:
            if self.fallback is None:
                raise

            logger.warning(
                "Primary LLM failed; falling back to secondary provider.",
                extra={
                    "primary_provider": self.primary.provider_name,
                    "primary_model": self.primary.model_name,
                    "fallback_provider": self.fallback.provider_name,
                    "fallback_model": self.fallback.model_name,
                    "error": str(primary_exc),
                },
            )
            try:
                fallback_response = self.fallback.generate(
                    system_prompt=system_prompt,
                    messages=messages,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )
            except LLMError as fallback_exc:
                raise LLMProviderError(
                    f"Both primary ({self.primary.provider_name}) and fallback "
                    f"({self.fallback.provider_name}) LLM providers failed: "
                    f"primary={primary_exc}; fallback={fallback_exc}"
                ) from fallback_exc

            return replace(fallback_response, used_fallback=True)
