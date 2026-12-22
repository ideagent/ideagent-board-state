"""TaskState: the small, serialisable object you carry as agent/graph state.

It holds only identifiers. The facts live in the database, so the state stays tiny,
survives restarts, and can be rebuilt with TaskState.open(task_id, db_path).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import Phase, Task
from .store import Board, close_board, get_board
from .views import AgentView

TRANSITIONS: dict[Phase, set[Phase]] = {
    Phase.INTENT:    {Phase.DISCOVERY, Phase.ABORTED},
    Phase.DISCOVERY: {Phase.RISK, Phase.ABORTED},
    Phase.RISK:      {Phase.PLAN, Phase.ABORTED},
    Phase.PLAN:      {Phase.CONFIRM, Phase.ABORTED},
    Phase.CONFIRM:   {Phase.BUILD, Phase.PLAN, Phase.ABORTED},   # rejected -> replan
    Phase.BUILD:     {Phase.REVIEW, Phase.ABORTED},
    Phase.REVIEW:    {Phase.FIX, Phase.DELIVER, Phase.ESCALATED},
    Phase.FIX:       {Phase.REVIEW, Phase.ABORTED},
    Phase.DELIVER:   {Phase.DONE},
    Phase.ESCALATED: {Phase.FIX, Phase.DELIVER, Phase.ABORTED},  # after the user decides
    Phase.DONE:      set(),
    Phase.ABORTED:   set(),
}


class InvalidTransition(RuntimeError):
    pass


@dataclass
class TaskState:
    task_id: str
    db_path: str = ":memory:"
    max_review_rounds: int = 3
    # Optional custom phase graph (dict[Phase, set[Phase]]). Defaults to TRANSITIONS,
    # so other projects can define their own flow or use the board without advance().
    transitions: dict[Phase, set[Phase]] | None = field(default=None, repr=False)

    def _graph(self) -> dict[Phase, set[Phase]]:
        return self.transitions if self.transitions is not None else TRANSITIONS

    # -- construction -----------------------------------------------------
    @classmethod
    def create(cls, user_prompt: str, db_path: str | Path = ":memory:", *,
               max_review_rounds: int = 3, orchestrator_thread_id: str | None = None,
               meta: dict[str, Any] | None = None) -> "TaskState":
        board = get_board(db_path)
        task = board.create_task(user_prompt, orchestrator_thread_id=orchestrator_thread_id,
                                 meta=meta)
        return cls(task.id, str(db_path), max_review_rounds)

    @classmethod
    def open(cls, task_id: str, db_path: str | Path, *, max_review_rounds: int = 3) -> "TaskState":
        state = cls(task_id, str(db_path), max_review_rounds)
        state.task  # raises KeyError if the task does not exist
        return state

    # -- (de)serialisation for LangGraph / JSON checkpoints ----------------
    def to_dict(self) -> dict[str, Any]:
        d = {"task_id": self.task_id, "db_path": self.db_path,
             "max_review_rounds": self.max_review_rounds}
        if self.transitions is not None:
            d["transitions"] = {p.value: sorted(t.value for t in ts)
                                for p, ts in self.transitions.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskState":
        tr = d.get("transitions")
        transitions = ({Phase(k): {Phase(v) for v in vs} for k, vs in tr.items()}
                       if tr else None)
        return cls(d["task_id"], d.get("db_path", ":memory:"),
                   d.get("max_review_rounds", 3), transitions)

    def close(self) -> bool:
        """Close this task's database connection (see close_board)."""
        return close_board(self.db_path)

    # -- access -----------------------------------------------------------
    @property
    def board(self) -> Board:
        return get_board(self.db_path)

    @property
    def task(self) -> Task:
        return self.board.get_task(self.task_id)

    @property
    def phase(self) -> Phase:
        return Phase(self.task.phase)

    @property
    def review_round(self) -> int:
        return self.task.review_round

    @property
    def user_prompt(self) -> str:
        return self.task.user_prompt

    def agent(self, name: str, role: str | None = None, *, thread_id: str | None = None,
              **kw: Any) -> AgentView:
        """Scoped handle for one agent. role defaults to the agent name."""
        return AgentView(self.board, self.task_id, name, role or name, thread_id, **kw)

    # -- control flow -----------------------------------------------------
    def advance(self, to: Phase | str, *, agent: str = "orchestrator", force: bool = False) -> Phase:
        to = Phase(getattr(to, "value", to))
        cur = self.phase
        graph = self._graph()
        if not force and to not in graph.get(cur, set()):
            raise InvalidTransition(f"{cur.value} -> {to.value} is not allowed")
        self.board.set_phase(self.task_id, to, agent=agent, bump_review_round=(to is Phase.REVIEW))
        return to

    def route_after_review(self, *, agent: str = "orchestrator") -> Phase:
        """Deterministic loop control: no open findings -> deliver; rounds left -> fix;
        otherwise escalate to the user. Use as a conditional-edge function."""
        if self.phase is not Phase.REVIEW:
            raise InvalidTransition("route_after_review requires phase=review")
        if not self.board.list_findings(self.task_id, status="open"):
            nxt = Phase.DELIVER
        elif self.review_round < self.max_review_rounds:
            nxt = Phase.FIX
        else:
            nxt = Phase.ESCALATED
        return self.advance(nxt, agent=agent)

    def report_data(self) -> dict[str, Any]:
        return self.board.report_data(self.task_id)

    # -- handoff / resume ---------------------------------------------------
    def resume_summary(self) -> dict[str, Any]:
        """Restart data for the orchestrator: phase + review_round, open items with
        assignee and status, each agent's last event and last handoff, open findings
        count, and the latest working-state snapshot (if any)."""
        return self.board.resume_data(self.task_id)

    def sync_plan(self, items: list[dict[str, Any]], *, agent: str = "orchestrator") -> list:
        """Idempotently mirror the orchestrator's todo list (e.g. deepagents
        write_todos: [{content, status}]) onto plan items. Statuses
        pending/in_progress/completed map to todo/doing/done."""
        return self.board.sync_plan(self.task_id, items, agent=agent)

    def save_working_state(self, **kw: Any):
        """Append a versioned working-state snapshot (phase, todos, assignments,
        last handoffs, scratch). Never message history."""
        return self.board.save_working_state(self.task_id, **kw)

    def working_state(self, *, version: int | None = None):
        return self.board.get_working_state(self.task_id, version=version)
