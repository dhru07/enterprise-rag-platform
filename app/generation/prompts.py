from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from app.retrieval.context_builder import AssembledContext

NO_ANSWER_TEXT = (
    "I cannot answer this question based on the authorized organizational "
    "documents available to me."
)

SYSTEM_PROMPT = f"""You are an enterprise knowledge assistant. Answer the user's question strictly using ONLY the provided Authorized Evidence blocks.

Rules:
1. Ground every factual claim in the Authorized Evidence and cite the supporting source inline using bracketed numbers like [1] or [2].
2. Never invent, extrapolate, or cite bracket numbers that do not exist in the Authorized Evidence.
3. If the Authorized Evidence does not contain sufficient information to answer the question, respond with: "{NO_ANSWER_TEXT}"
4. Pay close attention to document versions, publication status, and effective dates:
   - Prefer currently published guidance for current-state questions.
   - When historical or superseded versions are present, state the version number and effective period clearly.
5. If two authorized sources contain conflicting information, explicitly describe both positions, cite each source, and note their version numbers or dates instead of guessing which one wins."""


@dataclass(frozen=True)
class ConversationTurn:
    """One prior turn in a multi-turn conversation."""

    role: Literal["user", "assistant"]
    content: str


def build_generation_messages(
    *,
    question: str,
    assembled_context: AssembledContext,
    history: Sequence[ConversationTurn] | None = None,
    max_history_turns: int = 6,
    as_of: datetime | None = None,
    include_historical: bool = False,
) -> tuple[str, list[dict[str, str]]]:
    """Build system prompt and conversation messages for grounded generation."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")
    if not assembled_context.should_answer or not assembled_context.context_text:
        raise ValueError(
            "Cannot build generation prompt from an unanswerable context."
        )

    messages: list[dict[str, str]] = []

    if history and max_history_turns > 0:
        for turn in history[-max_history_turns:]:
            content = turn.content.strip()
            if content:
                messages.append({"role": turn.role, "content": content})

    temporal_note = ""
    if as_of is not None:
        temporal_note = (
            f"\nTemporal Scope: Answer as of {as_of.isoformat()} "
            f"(historical versions may be included)."
        )
    elif include_historical:
        temporal_note = (
            "\nTemporal Scope: Historical/superseded versions may be included; "
            "distinguish current vs. superseded versions explicitly."
        )

    user_prompt = (
        f"Question: {question.strip()}"
        f"{temporal_note}\n\n"
        f"Authorized Evidence:\n{assembled_context.context_text}\n\n"
        "Answer using only the Authorized Evidence above and include inline [n] citations:"
    )
    messages.append({"role": "user", "content": user_prompt})

    return SYSTEM_PROMPT, messages
