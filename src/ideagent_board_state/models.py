"""Plain data types. No behaviour, no I/O."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any


class EventType(str, Enum):
    INTENT = "intent"
    DISCOVERY_NOTE = "discovery_note"
    RISK = "risk"
    PLAN_ITEM = "plan_item"
    PLAN_ITEM_STATUS = "plan_item_status"
    DECISION = "decision"
    USER_CONFIRMATION = "user_confirmation"
    MESSAGE = "message"              # orchestrator thread
    TOOL_CALL = "tool_call"
    FILE_CHANGED = "file_changed"
    FINDING = "finding"
    FINDING_STATUS = "finding_status"
    PHASE_CHANGE = "phase_change"
    DELIVERY = "delivery"
    HANDOFF = "handoff"              # agent finished/stopped: done / remaining / open_questions
    ASSIGNMENT = "assignment"        # orchestrator assigned a plan item to an agent


class Phase(str, Enum):
    INTENT = "intent"
    DISCOVERY = "discovery"
    RISK = "risk"
    PLAN = "plan"
    CONFIRM = "confirm"
    BUILD = "build"
    REVIEW = "review"
    FIX = "fix"
    DELIVER = "deliver"
    DONE = "done"
    ESCALATED = "escalated"   # review rounds exhausted, findings still open
    ABORTED = "aborted"       # user rejected / cancelled


class FindingCategory(str, Enum):
    SAFETY = "safety"
    LINT = "lint"
    SIMPLIFY = "simplify"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FindingStatus(str, Enum):
    OPEN = "open"
    FIXED = "fixed"
    WONTFIX = "wontfix"


class ItemStatus(str, Enum):
    TODO = "todo"
    DOING = "doing"
    DONE = "done"
    BLOCKED = "blocked"


class _Dict:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Task(_Dict):
    id: str
    created_at: float
    user_prompt: str
    status: str
    phase: str
    review_round: int
    orchestrator_thread_id: str | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class Event(_Dict):
    id: int
    task_id: str
    ts: float
    agent: str
    role: str
    type: str
    payload: dict[str, Any]
    parent_id: int | None
    thread_id: str | None


@dataclass(frozen=True)
class Finding(_Dict):
    id: int
    task_id: str
    event_id: int
    category: str
    severity: str
    file: str | None
    line: int | None
    description: str
    status: str
    round: int
    agent: str


@dataclass(frozen=True)
class PlanItem(_Dict):
    id: int
    task_id: str
    event_id: int
    position: int
    title: str
    description: str
    assignee: str | None
    status: str


@dataclass(frozen=True)
class WorkingState(_Dict):
    """One versioned snapshot of the orchestrator's working state for a task.

    Holds phase/todos/assignments/last handoffs plus a small scratch dict.
    Never message history — the LangGraph checkpointer owns transcripts.
    """
    task_id: str
    version: int
    saved_at: float
    phase: str
    todos: list[dict[str, Any]]
    assignments: list[dict[str, Any]]
    last_handoffs: list[dict[str, Any]]
    scratch: dict[str, Any]
