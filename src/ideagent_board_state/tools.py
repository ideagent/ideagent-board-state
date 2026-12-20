"""Framework-agnostic tool wrappers so an LLM can use the board.

`BoardTools(view)` exposes `.query(...)` and `.post(...)` returning JSON-safe values,
plus `.schemas` (JSON-schema tool definitions). Wrap them for LangChain/MCP/etc.
"""
from __future__ import annotations

from typing import Any

from .models import EventType
from .views import AgentView

# Event types an LLM may post directly. Findings, plan items and phase changes go
# through the typed API so their invariants hold.
LLM_POSTABLE = {EventType.DISCOVERY_NOTE, EventType.DECISION, EventType.RISK,
                EventType.FILE_CHANGED, EventType.INTENT, EventType.HANDOFF}


class BoardTools:
    def __init__(self, view: AgentView) -> None:
        self.view = view

    def query(self, type: str | None = None, limit: int = 20, since_id: int = 0) -> list[dict[str, Any]]:
        """Read events from the shared task board."""
        events = self.view.query([type] if type else None, limit=limit, since_id=since_id)
        return [e.to_dict() for e in events]

    def open_findings(self) -> list[dict[str, Any]]:
        return [f.to_dict() for f in self.view.open_findings()]

    def post(self, type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Write a note, decision, risk, file change or handoff to the shared task board."""
        if EventType(type) not in LLM_POSTABLE:
            raise ValueError(f"agents may not post {type!r} directly")
        return self.view.post(type, payload).to_dict()

    @property
    def schemas(self) -> list[dict[str, Any]]:
        types = sorted(t.value for t in EventType)
        return [
            {"name": "board_query",
             "description": "Read events from the shared task board (plan, notes, decisions, findings...).",
             "input_schema": {"type": "object", "properties": {
                 "type": {"type": "string", "enum": types},
                 "limit": {"type": "integer", "default": 20},
                 "since_id": {"type": "integer", "default": 0}}}},
            {"name": "board_open_findings",
             "description": "List open review findings for this task.",
             "input_schema": {"type": "object", "properties": {}}},
            {"name": "board_post",
             "description": "Record a note, decision, risk, file change or handoff on the shared task board.",
             "input_schema": {"type": "object", "required": ["type", "payload"], "properties": {
                 "type": {"type": "string", "enum": sorted(t.value for t in LLM_POSTABLE)},
                 "payload": {"type": "object"}}}},
        ]
