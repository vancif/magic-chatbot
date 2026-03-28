"""Shared data models for the magic chatbot workflow."""

from dataclasses import dataclass, field
from typing import TypedDict


class KnowledgeItem(TypedDict):
    """Represents a single knowledge item from tool execution."""
    tool: str
    task: str
    result: str


@dataclass
class WorkflowSession:
    """Session state for the linear native workflow."""
    history: list[dict[str, str]] = field(default_factory=list)
    # knowledge is a JSON-like array of objects: [{"tool", "task", "result"}]
    knowledge: list[KnowledgeItem] = field(default_factory=list)
    writer_thinking: list[str] = field(default_factory=list)
