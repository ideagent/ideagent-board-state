"""SQLite-backed board. One file, standard SQL, stdlib only."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .models import (
    Event, EventType, Finding, FindingCategory, FindingStatus, ItemStatus,
    Phase, PlanItem, Severity, Task, WorkingState,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id                     TEXT PRIMARY KEY,
    created_at             REAL NOT NULL,
    user_prompt            TEXT NOT NULL,
    status                 TEXT NOT NULL DEFAULT 'active',
    phase                  TEXT NOT NULL DEFAULT 'intent',
    review_round           INTEGER NOT NULL DEFAULT 0,
    orchestrator_thread_id TEXT,
    meta_json              TEXT NOT NULL DEFAULT '{}'
);

-- The original request is the source of truth: never editable.
CREATE TRIGGER IF NOT EXISTS tasks_prompt_immutable
BEFORE UPDATE OF user_prompt ON tasks
BEGIN SELECT RAISE(ABORT, 'tasks.user_prompt is immutable'); END;

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id      TEXT NOT NULL REFERENCES tasks(id),
    ts           REAL NOT NULL,
    agent        TEXT NOT NULL,
    role         TEXT NOT NULL,
    type         TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    parent_id    INTEGER REFERENCES events(id),
    thread_id    TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_task_type ON events(task_id, type, id);
CREATE INDEX IF NOT EXISTS idx_events_thread    ON events(task_id, thread_id, id);

-- Append-only log.
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;

CREATE TABLE IF NOT EXISTS findings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT NOT NULL REFERENCES tasks(id),
    event_id    INTEGER NOT NULL REFERENCES events(id),
    category    TEXT NOT NULL,
    severity    TEXT NOT NULL,
    file        TEXT,
    line        INTEGER,
    description TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',
    round       INTEGER NOT NULL,
    agent       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_findings_task ON findings(task_id, status, category);

CREATE TABLE IF NOT EXISTS plan_items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id     TEXT NOT NULL REFERENCES tasks(id),
    event_id    INTEGER NOT NULL REFERENCES events(id),
    position    INTEGER NOT NULL,
    title       TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    assignee    TEXT,
    status      TEXT NOT NULL DEFAULT 'todo'
);
CREATE INDEX IF NOT EXISTS idx_plan_task ON plan_items(task_id, position);

-- Versioned orchestrator working-state snapshots (append-only history; reads
-- return the latest version). Never stores message history.
CREATE TABLE IF NOT EXISTS working_state (
    task_id         TEXT NOT NULL REFERENCES tasks(id),
    version         INTEGER NOT NULL,
    saved_at        REAL NOT NULL,
    phase           TEXT NOT NULL,
    todos_json      TEXT NOT NULL DEFAULT '[]',
    assignments_json TEXT NOT NULL DEFAULT '[]',
    handoffs_json   TEXT NOT NULL DEFAULT '[]',
    scratch_json    TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (task_id, version)
);
CREATE INDEX IF NOT EXISTS idx_working_state_task ON working_state(task_id, version);
"""


def _val(x: Any) -> Any:
    """Enum or str -> str."""
    return getattr(x, "value", x)


class Board:
    """Thread-safe handle to one SQLite database holding many tasks."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self.path, check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA busy_timeout = 5000")
        self._conn.executescript(SCHEMA)

    # -- plumbing ---------------------------------------------------------
    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def _all(self, sql: str, args: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(args)).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- mappers ----------------------------------------------------------
    @staticmethod
    def _task(r: sqlite3.Row) -> Task:
        return Task(r["id"], r["created_at"], r["user_prompt"], r["status"],
                    r["phase"], r["review_round"], r["orchestrator_thread_id"],
                    json.loads(r["meta_json"]))

    @staticmethod
    def _event(r: sqlite3.Row) -> Event:
        return Event(r["id"], r["task_id"], r["ts"], r["agent"], r["role"],
                     r["type"], json.loads(r["payload_json"]),
                     r["parent_id"], r["thread_id"])

    @staticmethod
    def _finding(r: sqlite3.Row) -> Finding:
        return Finding(r["id"], r["task_id"], r["event_id"], r["category"],
                       r["severity"], r["file"], r["line"], r["description"],
                       r["status"], r["round"], r["agent"])

    @staticmethod
    def _item(r: sqlite3.Row) -> PlanItem:
        return PlanItem(r["id"], r["task_id"], r["event_id"], r["position"],
                        r["title"], r["description"], r["assignee"], r["status"])

    @staticmethod
    def _working_state(r: sqlite3.Row) -> WorkingState:
        return WorkingState(r["task_id"], r["version"], r["saved_at"], r["phase"],
                            json.loads(r["todos_json"]), json.loads(r["assignments_json"]),
                            json.loads(r["handoffs_json"]), json.loads(r["scratch_json"]))

    # -- tasks ------------------------------------------------------------
    def create_task(
        self,
        user_prompt: str,
        *,
        orchestrator_thread_id: str | None = None,
        meta: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> Task:
        tid = task_id or uuid.uuid4().hex[:12]
        with self._tx() as c:
            c.execute(
                "INSERT INTO tasks(id, created_at, user_prompt, orchestrator_thread_id, meta_json)"
                " VALUES (?,?,?,?,?)",
                (tid, time.time(), user_prompt, orchestrator_thread_id,
                 json.dumps(meta or {})),
            )
        return self.get_task(tid)

    def get_task(self, task_id: str) -> Task:
        rows = self._all("SELECT * FROM tasks WHERE id = ?", (task_id,))
        if not rows:
            raise KeyError(f"unknown task {task_id!r}")
        return self._task(rows[0])

    def list_tasks(self, status: str | None = None, limit: int = 50,
                   thread_id: str | None = None) -> list[Task]:
        sql, args = "SELECT * FROM tasks", []
        where: list[str] = []
        if status:
            where.append("status = ?"); args.append(status)
        if thread_id is not None:
            where.append("orchestrator_thread_id = ?"); args.append(thread_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY created_at DESC LIMIT ?"; args.append(limit)
        return [self._task(r) for r in self._all(sql, args)]

    def find_task(self, *, thread_id: str | None = None, task_id: str | None = None) -> Task | None:
        """Look up a task by orchestrator_thread_id (or by id). None if not found."""
        if task_id is not None:
            try:
                return self.get_task(task_id)
            except KeyError:
                return None
        if thread_id is None:
            raise ValueError("find_task needs thread_id= or task_id=")
        rows = self._all("SELECT * FROM tasks WHERE orchestrator_thread_id = ?"
                         " ORDER BY created_at DESC LIMIT 1", (thread_id,))
        return self._task(rows[0]) if rows else None

    def set_phase(self, task_id: str, phase: Phase | str, *, agent: str = "orchestrator",
                  bump_review_round: bool = False) -> Task:
        phase = _val(phase)
        with self._tx() as c:
            old = c.execute("SELECT phase, review_round FROM tasks WHERE id=?",
                            (task_id,)).fetchone()
            if old is None:
                raise KeyError(f"unknown task {task_id!r}")
            rnd = old["review_round"] + (1 if bump_review_round else 0)
            status = "done" if phase == Phase.DONE.value else (
                phase if phase in (Phase.ESCALATED.value, Phase.ABORTED.value) else "active")
            c.execute("UPDATE tasks SET phase=?, review_round=?, status=? WHERE id=?",
                      (phase, rnd, status, task_id))
            self._insert_event(c, task_id, agent, "orchestrator",
                               EventType.PHASE_CHANGE,
                               {"from": old["phase"], "to": phase, "review_round": rnd})
        return self.get_task(task_id)

    # -- events -----------------------------------------------------------
    def _insert_event(self, c: sqlite3.Connection, task_id: str, agent: str, role: str,
                      type_: EventType | str, payload: dict[str, Any],
                      parent_id: int | None = None, thread_id: str | None = None) -> int:
        cur = c.execute(
            "INSERT INTO events(task_id, ts, agent, role, type, payload_json, parent_id, thread_id)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (task_id, time.time(), agent, role, EventType(_val(type_)).value,
             json.dumps(payload, default=str), parent_id, thread_id),
        )
        return int(cur.lastrowid)

    def post(self, task_id: str, type_: EventType | str, payload: dict[str, Any], *,
             agent: str, role: str = "agent", parent_id: int | None = None,
             thread_id: str | None = None) -> Event:
        with self._tx() as c:
            eid = self._insert_event(c, task_id, agent, role, type_, payload,
                                     parent_id, thread_id)
        return self.get_event(eid)

    def get_event(self, event_id: int) -> Event:
        rows = self._all("SELECT * FROM events WHERE id = ?", (event_id,))
        if not rows:
            raise KeyError(f"unknown event {event_id}")
        return self._event(rows[0])

    def query(self, task_id: str, *, types: Iterable[EventType | str] | None = None,
              agent: str | None = None, role: str | None = None,
              thread_id: str | None = None, since_id: int = 0, limit: int = 100,
              newest_first: bool = False) -> list[Event]:
        sql, args = "SELECT * FROM events WHERE task_id = ? AND id > ?", [task_id, since_id]
        if types is not None:
            t = [EventType(_val(x)).value for x in types]
            if not t:
                return []
            sql += f" AND type IN ({','.join('?' * len(t))})"; args += t
        for col, v in (("agent", agent), ("role", role), ("thread_id", thread_id)):
            if v is not None:
                sql += f" AND {col} = ?"; args.append(v)
        sql += f" ORDER BY id {'DESC' if newest_first else 'ASC'} LIMIT ?"; args.append(limit)
        return [self._event(r) for r in self._all(sql, args)]

    # -- findings ---------------------------------------------------------
    def add_finding(self, task_id: str, *, agent: str, category: FindingCategory | str,
                    description: str, severity: Severity | str = Severity.MEDIUM,
                    file: str | None = None, line: int | None = None,
                    round: int | None = None) -> Finding:
        category, severity = FindingCategory(_val(category)).value, Severity(_val(severity)).value
        with self._tx() as c:
            rnd = round if round is not None else c.execute(
                "SELECT review_round FROM tasks WHERE id=?", (task_id,)).fetchone()[0]
            eid = self._insert_event(c, task_id, agent, "reviewer", EventType.FINDING, {
                "category": category, "severity": severity, "file": file,
                "line": line, "description": description, "round": rnd})
            cur = c.execute(
                "INSERT INTO findings(task_id,event_id,category,severity,file,line,description,round,agent)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (task_id, eid, category, severity, file, line, description, rnd, agent))
            fid = cur.lastrowid
        return self.get_finding(fid)

    def get_finding(self, finding_id: int) -> Finding:
        rows = self._all("SELECT * FROM findings WHERE id=?", (finding_id,))
        if not rows:
            raise KeyError(f"unknown finding {finding_id}")
        return self._finding(rows[0])

    def list_findings(self, task_id: str, *, status: FindingStatus | str | None = None,
                      category: FindingCategory | str | None = None,
                      file: str | None = None, round: int | None = None) -> list[Finding]:
        sql, args = "SELECT * FROM findings WHERE task_id = ?", [task_id]
        for col, v in (("status", status), ("category", category),
                       ("file", file), ("round", round)):
            if v is not None:
                sql += f" AND {col} = ?"; args.append(_val(v))
        sql += " ORDER BY id"
        return [self._finding(r) for r in self._all(sql, args)]

    def set_finding_status(self, finding_id: int, status: FindingStatus | str, *,
                           agent: str, note: str = "") -> Finding:
        status = FindingStatus(_val(status)).value
        f = self.get_finding(finding_id)
        with self._tx() as c:
            c.execute("UPDATE findings SET status=? WHERE id=?", (status, finding_id))
            self._insert_event(c, f.task_id, agent, "agent", EventType.FINDING_STATUS,
                               {"finding_id": finding_id, "from": f.status,
                                "to": status, "note": note}, parent_id=f.event_id)
        return self.get_finding(finding_id)

    # -- plan items -------------------------------------------------------
    def add_plan_item(self, task_id: str, *, agent: str, title: str, description: str = "",
                      assignee: str | None = None, position: int | None = None) -> PlanItem:
        with self._tx() as c:
            pos = position if position is not None else c.execute(
                "SELECT COALESCE(MAX(position), 0) + 1 FROM plan_items WHERE task_id=?",
                (task_id,)).fetchone()[0]
            eid = self._insert_event(c, task_id, agent, "orchestrator", EventType.PLAN_ITEM,
                                     {"title": title, "description": description,
                                      "assignee": assignee, "position": pos})
            cur = c.execute(
                "INSERT INTO plan_items(task_id,event_id,position,title,description,assignee)"
                " VALUES (?,?,?,?,?,?)", (task_id, eid, pos, title, description, assignee))
            iid = cur.lastrowid
        return self._item(self._all("SELECT * FROM plan_items WHERE id=?", (iid,))[0])

    def list_plan_items(self, task_id: str, status: ItemStatus | str | None = None) -> list[PlanItem]:
        sql, args = "SELECT * FROM plan_items WHERE task_id = ?", [task_id]
        if status is not None:
            sql += " AND status = ?"; args.append(_val(status))
        sql += " ORDER BY position, id"
        return [self._item(r) for r in self._all(sql, args)]

    def set_plan_item_status(self, item_id: int, status: ItemStatus | str, *,
                             agent: str, note: str = "") -> PlanItem:
        status = ItemStatus(_val(status)).value
        rows = self._all("SELECT * FROM plan_items WHERE id=?", (item_id,))
        if not rows:
            raise KeyError(f"unknown plan item {item_id}")
        old = self._item(rows[0])
        with self._tx() as c:
            c.execute("UPDATE plan_items SET status=? WHERE id=?", (status, item_id))
            self._insert_event(c, old.task_id, agent, "agent", EventType.PLAN_ITEM_STATUS,
                               {"item_id": item_id, "from": old.status, "to": status,
                                "note": note}, parent_id=old.event_id)
        return self._item(self._all("SELECT * FROM plan_items WHERE id=?", (item_id,))[0])

    # -- assignments ------------------------------------------------------
    def assign(self, task_id: str, item_id: int, agent: str, *,
               assigned_by: str = "orchestrator") -> PlanItem:
        """Assign a plan item to an agent. Recorded as an ASSIGNMENT event and
        mirrored onto plan_items.assignee."""
        rows = self._all("SELECT * FROM plan_items WHERE id=? AND task_id=?",
                         (item_id, task_id))
        if not rows:
            raise KeyError(f"unknown plan item {item_id} in task {task_id!r}")
        item = self._item(rows[0])
        with self._tx() as c:
            c.execute("UPDATE plan_items SET assignee=? WHERE id=?", (agent, item_id))
            self._insert_event(c, task_id, assigned_by, "orchestrator",
                               EventType.ASSIGNMENT,
                               {"item_id": item_id, "title": item.title,
                                "assignee": agent},
                               parent_id=item.event_id)
        return self._item(self._all("SELECT * FROM plan_items WHERE id=?", (item_id,))[0])

    def assignments(self, task_id: str, agent: str | None = None) -> list[PlanItem]:
        """Plan items assigned to `agent` (or all assignments)."""
        sql = "SELECT * FROM plan_items WHERE task_id=? AND assignee IS NOT NULL"
        args: list[Any] = [task_id]
        if agent is not None:
            sql += " AND assignee=?"; args.append(agent)
        sql += " ORDER BY position, id"
        return [self._item(r) for r in self._all(sql, args)]

    def latest_handoffs(self, task_id: str, *, agent: str | None = None,
                        limit: int = 5) -> list[Event]:
        """Newest HANDOFF events, optionally for one agent only."""
        return self.query(task_id, types=[EventType.HANDOFF], agent=agent,
                          limit=limit, newest_first=True)

    # -- plan sync (idempotent mirror of an external todo list) -----------
    _TODO_STATUS_MAP = {"pending": ItemStatus.TODO, "in_progress": ItemStatus.DOING,
                        "completed": ItemStatus.DONE, "done": ItemStatus.DONE,
                        "blocked": ItemStatus.BLOCKED}

    def sync_plan(self, task_id: str, items: list[dict[str, Any]], *,
                  agent: str = "orchestrator") -> list[PlanItem]:
        """Idempotently mirror an external todo list (e.g. deepagents write_todos)
        onto plan items. Items are matched by content (title); new ones are added,
        status changes are applied, existing items are never duplicated.
        Statuses pending/in_progress/completed map to todo/doing/done."""
        existing = {i.title: i for i in self.list_plan_items(task_id)}
        seen: set[str] = set()
        with self._tx() as c:
            for raw in items:
                title = str(raw.get("content") or raw.get("title") or "").strip()
                if not title:
                    continue
                seen.add(title)
                status = self._TODO_STATUS_MAP.get(
                    str(raw.get("status", "pending")).lower(), ItemStatus.TODO)
                if title in existing:
                    item = existing[title]
                    if item.status != status.value:
                        c.execute("UPDATE plan_items SET status=? WHERE id=?",
                                  (status.value, item.id))
                        self._insert_event(c, task_id, agent, "orchestrator",
                                           EventType.PLAN_ITEM_STATUS,
                                           {"item_id": item.id, "from": item.status,
                                            "to": status.value, "note": "sync_plan"},
                                           parent_id=item.event_id)
                else:
                    pos = c.execute(
                        "SELECT COALESCE(MAX(position), 0) + 1 FROM plan_items WHERE task_id=?",
                        (task_id,)).fetchone()[0]
                    eid = self._insert_event(c, task_id, agent, "orchestrator",
                                             EventType.PLAN_ITEM,
                                             {"title": title,
                                              "description": str(raw.get("description", "")),
                                              "assignee": raw.get("assignee"),
                                              "position": pos})
                    c.execute(
                        "INSERT INTO plan_items(task_id,event_id,position,title,description,assignee,status)"
                        " VALUES (?,?,?,?,?,?,?)",
                        (task_id, eid, pos, title, str(raw.get("description", "")),
                         raw.get("assignee"), status.value))
        return self.list_plan_items(task_id)

    # -- versioned working state ------------------------------------------
    def save_working_state(self, task_id: str, *, todos: list[dict[str, Any]] | None = None,
                           assignments: list[dict[str, Any]] | None = None,
                           last_handoffs: list[dict[str, Any]] | None = None,
                           scratch: dict[str, Any] | None = None,
                           phase: Phase | str | None = None) -> WorkingState:
        """Append a new versioned working-state snapshot. Old versions are kept;
        reads return the latest. Never stores message history."""
        task = self.get_task(task_id)
        if todos is None:
            todos = [{"content": i.title, "status": i.status} for i in self.list_plan_items(task_id)]
        if assignments is None:
            assignments = [i.to_dict() for i in self.assignments(task_id)]
        if last_handoffs is None:
            last_handoffs = [e.payload | {"agent": e.agent, "event_id": e.id}
                             for e in self.latest_handoffs(task_id, limit=10)]
        scratch = dict(scratch or {})
        with self._tx() as c:
            ver = c.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM working_state WHERE task_id=?",
                            (task_id,)).fetchone()[0]
            c.execute(
                "INSERT INTO working_state(task_id,version,saved_at,phase,todos_json,"
                "assignments_json,handoffs_json,scratch_json) VALUES (?,?,?,?,?,?,?,?)",
                (task_id, ver, time.time(), _val(phase) if phase else task.phase,
                 json.dumps(todos, default=str), json.dumps(assignments, default=str),
                 json.dumps(last_handoffs, default=str), json.dumps(scratch, default=str)))
        return self.get_working_state(task_id)

    def get_working_state(self, task_id: str, *, version: int | None = None) -> WorkingState:
        """Latest working-state snapshot (or a specific version)."""
        if version is None:
            rows = self._all("SELECT * FROM working_state WHERE task_id=?"
                             " ORDER BY version DESC LIMIT 1", (task_id,))
        else:
            rows = self._all("SELECT * FROM working_state WHERE task_id=? AND version=?",
                             (task_id, version))
        if not rows:
            raise KeyError(f"no working state for task {task_id!r}")
        return self._working_state(rows[0])

    def list_working_state_versions(self, task_id: str) -> list[WorkingState]:
        return [self._working_state(r) for r in self._all(
            "SELECT * FROM working_state WHERE task_id=? ORDER BY version", (task_id,))]

    # -- resume summary ---------------------------------------------------
    def resume_data(self, task_id: str) -> dict[str, Any]:
        """Everything an orchestrator needs to restart exactly where it stopped:
        phase/review_round, open items with assignee+status, each agent's last
        event and last handoff, and the open-findings count."""
        task = self.get_task(task_id)
        items = self.list_plan_items(task_id)
        open_items = [i.to_dict() for i in items if i.status != ItemStatus.DONE.value]
        agents: dict[str, dict[str, Any]] = {}
        for e in self.query(task_id, limit=100_000):
            a = agents.setdefault(e.agent, {"agent": e.agent, "last_event": None,
                                            "last_handoff": None})
            if a["last_event"] is None or e.id > a["last_event"]["id"]:
                a["last_event"] = e.to_dict()
            if e.type == EventType.HANDOFF.value and (
                    a["last_handoff"] is None or e.id > a["last_handoff"]["id"]):
                a["last_handoff"] = e.to_dict()
        return {
            "task_id": task.id,
            "user_prompt": task.user_prompt,
            "phase": task.phase,
            "status": task.status,
            "review_round": task.review_round,
            "orchestrator_thread_id": task.orchestrator_thread_id,
            "open_items": open_items,
            "agents": list(agents.values()),
            "open_findings_count": len(self.list_findings(task_id, status="open")),
            "working_state": (self.get_working_state(task_id).to_dict()
                              if self._all("SELECT 1 FROM working_state WHERE task_id=? LIMIT 1",
                                           (task_id,)) else None),
        }

    # -- aggregates (ground truth for the delivery report) ----------------
    def files_changed(self, task_id: str) -> list[dict[str, Any]]:
        """Latest record per file, from file_changed events."""
        latest: dict[str, dict[str, Any]] = {}
        for e in self.query(task_id, types=[EventType.FILE_CHANGED], limit=100_000):
            f = e.payload.get("file")
            if f:
                latest[f] = {**e.payload, "event_id": e.id, "agent": e.agent}
        return list(latest.values())

    def report_data(self, task_id: str) -> dict[str, Any]:
        """Everything a delivery report needs, taken from recorded facts only."""
        task = self.get_task(task_id)
        findings = self.list_findings(task_id)
        by_status: dict[str, int] = {}
        for f in findings:
            by_status[f.status] = by_status.get(f.status, 0) + 1
        return {
            "task_id": task.id,
            "user_prompt": task.user_prompt,
            "phase": task.phase,
            "review_rounds": task.review_round,
            "plan": [i.to_dict() for i in self.list_plan_items(task_id)],
            "files_changed": self.files_changed(task_id),
            "findings_by_status": by_status,
            "open_findings": [f.to_dict() for f in findings if f.status == "open"],
            "decisions": [e.payload for e in self.query(task_id, types=[EventType.DECISION])],
            "checks": [e.payload for e in self.query(task_id, types=[EventType.TOOL_CALL])
                       if e.payload.get("kind") == "check"],
        }


# One Board per database path per process, so every node/agent shares the connection.
_REGISTRY: dict[str, Board] = {}
_REGISTRY_LOCK = threading.Lock()


def close_board(path: str | Path) -> bool:
    """Close the cached board for `path` and forget it, so the next get_board()
    opens a new connection. Returns False if it was not open. AgentViews created
    before the call must not be used afterwards."""
    with _REGISTRY_LOCK:
        board = _REGISTRY.pop(str(path), None)
    if board is None:
        return False
    board.close()
    return True


def get_board(path: str | Path = ":memory:") -> Board:
    key = str(path)
    with _REGISTRY_LOCK:
        if key not in _REGISTRY:
            _REGISTRY[key] = Board(key)
        return _REGISTRY[key]
