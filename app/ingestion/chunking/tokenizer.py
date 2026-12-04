from functools import cached_property
from typing import Protocol

import tiktoken


class TokenCounter(Protocol):
    """Protocol for counting tokens and splitting oversized text by token budget."""

    def count_tokens(self, text: str) -> int:
        """Count tokens in the supplied text."""
        ...

    def split_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        """Split text into token-bounded windows with optional overlap."""
        ...

    def tail_tokens(self, text: str, max_tokens: int) -> str:
        """Return up to the last max_tokens from text."""
        ...


def _validate_window_params(max_tokens: int, overlap_tokens: int) -> None:
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")
    if overlap_tokens < 0:
        raise ValueError("overlap_tokens cannot be negative.")
    if overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be smaller than max_tokens.")


class TiktokenCounter:
    """Exact OpenAI BPE token counter backed by tiktoken."""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        encoding_name: str | None = None,
    ) -> None:
        self.model = model
        self.encoding_name = encoding_name

    @cached_property
    def _encoding(self) -> tiktoken.Encoding:
        if self.encoding_name is not None:
            return tiktoken.get_encoding(self.encoding_name)
        try:
            return tiktoken.encoding_for_model(self.model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))

    def split_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        _validate_window_params(max_tokens, overlap_tokens)
        token_ids = self._encoding.encode(text)
        if not token_ids:
            return []

        step = max_tokens - overlap_tokens
        windows: list[str] = []

        for start in range(0, len(token_ids), step):
            slice_ids = token_ids[start : start + max_tokens]
            decoded = self._encoding.decode(slice_ids).strip()
            if decoded:
                windows.append(decoded)
            if start + max_tokens >= len(token_ids):
                break

        return windows

    def tail_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        token_ids = self._encoding.encode(text)
        if not token_ids:
            return ""
        return self._encoding.decode(token_ids[-max_tokens:]).strip()


class WhitespaceTokenCounter:
    """Deterministic whitespace token counter for offline tests."""

    def count_tokens(self, text: str) -> int:
        if not text.strip():
            return 0
        return len(text.split())

    def split_windows(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int = 0,
    ) -> list[str]:
        _validate_window_params(max_tokens, overlap_tokens)
        words = text.split()
        if not words:
            return []

        step = max_tokens - overlap_tokens
        windows: list[str] = []

        for start in range(0, len(words), step):
            chunk_words = words[start : start + max_tokens]
            windows.append(" ".join(chunk_words))
            if start + max_tokens >= len(words):
                break

        return windows

    def tail_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text.strip():
            return ""
        words = text.split()
        if not words:
            return ""
        return " ".join(words[-max_tokens:])
