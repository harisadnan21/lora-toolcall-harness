"""Canonical data schemas used across data generation, training, and eval.

Design notes
------------
We follow OpenAI/Anthropic-style tool schemas (name + JSON Schema parameters)
for two reasons:

1. Every chat template we care about (Qwen2.5, SmolLM2, Llama-3.1/3.2) already
   knows how to format these — we don't have to invent our own.
2. It matches what a production tool-use agent actually accepts, so nothing
   in this repo needs to be rewritten when we wire it into a real serving
   stack.

Pydantic v2 is used for validation so malformed fixtures/datasets fail loudly
at load time rather than silently poisoning a training run.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Role = Literal["system", "user", "assistant", "tool"]


class ToolParameter(BaseModel):
    """A single parameter in a tool's schema.

    We keep this intentionally simple: `type` is one of the JSON Schema
    primitives, plus optional `enum` and `description`. That covers ~95% of
    real-world tool schemas without us having to implement full JSON Schema.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "integer", "number", "boolean", "array", "object"]
    description: str = ""
    enum: list[Any] | None = None
    items: dict[str, Any] | None = None  # for arrays

    def to_json_schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.description:
            out["description"] = self.description
        if self.enum is not None:
            out["enum"] = self.enum
        if self.items is not None:
            out["items"] = self.items
        return out


class Tool(BaseModel):
    """A tool the model can call. Maps directly to OpenAI's tool schema."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    description: str
    parameters: dict[str, ToolParameter] = Field(default_factory=dict)
    required: list[str] = Field(default_factory=list)

    @field_validator("required")
    @classmethod
    def _required_must_be_declared(cls, v: list[str], info) -> list[str]:
        params = info.data.get("parameters", {})
        missing = [r for r in v if r not in params]
        if missing:
            raise ValueError(f"required args not in parameters: {missing}")
        return v

    def to_openai_schema(self) -> dict[str, Any]:
        """Render as the OpenAI function-calling schema most chat templates expect."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {k: v.to_json_schema() for k, v in self.parameters.items()},
                    "required": self.required,
                },
            },
        }


class ToolCall(BaseModel):
    """A single tool invocation — the thing the model is supposed to emit."""

    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    def canonical_json(self) -> str:
        """Stable serialization for comparison (sorted keys)."""
        import json

        return json.dumps(
            {"name": self.name, "arguments": self.arguments},
            sort_keys=True,
            separators=(",", ":"),
        )


class Message(BaseModel):
    """One turn of a conversation."""

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] | None = None
    tool_name: str | None = None  # populated on role="tool" to name which tool replied


class Example(BaseModel):
    """A single training / eval example.

    An Example carries enough context to both (a) train on it and (b) verify
    the model's output against expectations. `expected` is a dict so we can
    cheaply extend what we score without changing the schema every time.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    messages: list[Message]
    tools: list[Tool] = Field(default_factory=list)
    # Expected behavior — any subset may be set depending on the test case.
    expected_tool_call: ToolCall | None = None
    expected_refusal: bool = False
    expected_no_tool: bool = False  # model should answer in natural language, no tool
    tags: list[str] = Field(default_factory=list)
    notes: str = ""

    @field_validator("expected_tool_call")
    @classmethod
    def _tool_call_must_be_in_catalog(cls, v: ToolCall | None, info) -> ToolCall | None:
        if v is None:
            return v
        tools = info.data.get("tools", [])
        names = {t.name for t in tools}
        if v.name not in names:
            raise ValueError(f"expected_tool_call.name={v.name} not in tool catalog {names}")
        return v
