"""Framework-agnostic tool wrappers so an LLM can use the board.

`BoardTools(view)` exposes `.query(...)` and `.post(...)` returning JSON-safe values,
plus `.schemas` (JSON-schema tool definitions). Wrap them for LangChain/MCP/etc.
"""
from __future__ import annotations

from typing import Any

from .models import EventType, FindingCategory, FindingStatus, ItemStatus, Severity
from .views import AgentView

# Event types an LLM may post directly. Findings and plan items have their own tools
# so their tables stay in sync. Phase changes, user confirmation, assignment and
# delivery stay with the orchestrator code, so no agent can skip the human gate.
LLM_POSTABLE = {EventType.DISCOVERY_NOTE, EventType.DECISION, EventType.RISK,
                EventType.FILE_CHANGED, EventType.INTENT, EventType.HANDOFF,
                EventType.TOOL_CALL, EventType.MESSAGE}


_S, _I = {"type": "string"}, {"type": "integer"}


def _enum(cls: type) -> dict[str, Any]:
    return {"type": "string", "enum": [m.value for m in cls]}


def _tool(name: str, description: str, props: dict[str, Any],
          required: list[str] | None = None) -> dict[str, Any]:
    return {"name": name, "description": description, "input_schema": {
        "type": "object", "properties": props, "required": required or []}}


class BoardTools:
    def __init__(self, view: AgentView) -> None:
        self.view = view

    def query(self, type: str | None = None, limit: int = 20, since_id: int = 0) -> list[dict[str, Any]]:
        """Without arguments: the latest event per agent and type, plus every file change.
        With type: that type's newest `limit` events (all of them for file_changed).
        With since_id: everything after that id, up to `limit`."""
        types = [type] if type else None
        if since_id:
            events = self.view.query(types, since_id=since_id, limit=limit)
        elif type and type != EventType.FILE_CHANGED.value:
            events = self.view.query(types, limit=limit, newest_first=True)[::-1]
        else:
            latest = {}
            for e in self.view.query(types, limit=-1):   # -1: no SQLite limit
                key = e.id if e.type == EventType.FILE_CHANGED.value else (e.agent, e.type)
                latest[key] = e
            events = sorted(latest.values(), key=lambda e: e.id)
        return [e.to_dict() for e in events]

    def open_findings(self) -> list[dict[str, Any]]:
        return [f.to_dict() for f in self.view.open_findings()]

    def post(self, type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Write an event to the shared task board."""
        if EventType(type) not in LLM_POSTABLE:
            raise ValueError(f"agents may not post {type!r} directly")
        if EventType(type) is EventType.HANDOFF:
            return self.view.handoff(payload.get("done", []), payload.get("remaining", []),
                                     payload.get("open_questions", [])).to_dict()
        return self.view.post(type, payload).to_dict()

    def add_finding(self, category: str, description: str, severity: str = "medium",
                    file: str | None = None, line: int | None = None) -> dict[str, Any]:
        return self.view.add_finding(category, description, severity=severity,
                                     file=file, line=line).to_dict()

    def resolve_finding(self, finding_id: int, status: str = "fixed", note: str = "") -> dict[str, Any]:
        if self.view.board.get_finding(finding_id).task_id != self.view.task_id:
            raise ValueError(f"finding {finding_id} belongs to another task")
        return self.view.resolve_finding(finding_id, status, note).to_dict()

    def add_plan_item(self, title: str, description: str = "") -> dict[str, Any]:
        return self.view.board.add_plan_item(self.view.task_id, agent=self.view.agent,
                                             title=title, description=description).to_dict()

    def set_item(self, item_id: int, status: str, note: str = "") -> dict[str, Any]:
        if item_id not in {i.id for i in self.view.plan()}:
            raise ValueError(f"unknown plan item {item_id} in this task")
        return self.view.set_item(item_id, status, note).to_dict()

    def plan(self) -> list[dict[str, Any]]:
        return [i.to_dict() for i in self.view.plan()]

    @property
    def schemas(self) -> list[dict[str, Any]]:
        types = sorted(t.value for t in EventType)
        return [
            {"name": "board_query",
             "description": "Read the shared task board. No arguments: latest entry per agent and type, plus all file changes. Give a type for its history.",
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
            _tool("board_plan", "List the plan items of this task.", {}),
            _tool("board_add_plan_item", "Add a plan item.",
                  {"title": _S, "description": _S}, ["title"]),
            _tool("board_set_item", "Change a plan item's status.",
                  {"item_id": _I, "status": _enum(ItemStatus), "note": _S}, ["item_id", "status"]),
            _tool("board_add_finding", "Record a review finding.",
                  {"category": _enum(FindingCategory), "description": _S,
                   "severity": _enum(Severity), "file": _S, "line": _I},
                  ["category", "description"]),
            _tool("board_resolve_finding", "Close a review finding.",
                  {"finding_id": _I, "status": _enum(FindingStatus), "note": _S}, ["finding_id"]),
        ]
