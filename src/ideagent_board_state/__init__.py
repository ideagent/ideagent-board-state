"""ideagent-board-state: a shared, queryable task board for multi-agent workflows."""
from .models import (
    Event, EventType, Finding, FindingCategory, FindingStatus, ItemStatus,
    Phase, PlanItem, Severity, Task, WorkingState,
)
from .state import TRANSITIONS, InvalidTransition, TaskState
from .store import Board, close_board, get_board
from .tools import BoardTools
from .views import DEFAULT_READ_SCOPES, AgentView

__all__ = [
    "AgentView", "Board", "BoardTools", "DEFAULT_READ_SCOPES", "Event", "EventType",
    "Finding", "FindingCategory", "FindingStatus", "InvalidTransition", "ItemStatus",
    "Phase", "PlanItem", "Severity", "Task", "TaskState", "TRANSITIONS", "WorkingState",
    "close_board", "get_board",
]
__version__ = "0.3.1"
