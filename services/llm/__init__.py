"""llm-service: small QLoRA-tuned model served as GGUF by llama.cpp (Stage 7).

The router calls it only when needed, at most 3 tool-calling rounds per turn,
with a template fallback when it fails or times out (architecture rule).
"""

from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

MAX_NEW_TOKENS = 200
MAX_TOOL_ROUNDS = 3


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class GenerateRequest(BaseModel):
    messages: list[ChatMessage]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    max_new_tokens: int = Field(default=MAX_NEW_TOKENS, le=MAX_NEW_TOKENS)


class GenerateResult(BaseModel):
    content: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    model_version: str


class LlmClient(Protocol):
    """`POST /generate`."""

    def generate(self, request: GenerateRequest, *, timeout_s: float) -> GenerateResult: ...
