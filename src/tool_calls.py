from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, Field


class ToolCallOk(BaseModel):
    staus: Literal["ok"] = "ok"
    tool: str
    args: dict[str, Any]


class NoToolCall(BaseModel):
    status: Literal["no_tool_call"] = "no_tool_call"


class UnknownTool(BaseModel):
    status: Literal["unknown_tool"] = "unknown_tool"
    tool: str | None = None


class InvalidArguments(BaseModel):
    status: Literal["invalid_arguments"] = "invalid_arguments"
    tool: str | None = None


ParsedToolCall: TypeAlias = Annotated[
    ToolCallOk | NoToolCall | UnknownTool | InvalidArguments,
    Field(discriminator="status")
]
