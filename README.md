# ideagent-board-state

A shared handoff board for multi-agent workflows — SQLite-backed, stdlib only, no embeddings,
no dependency on IDEAgent or LangGraph.

An orchestrator spawns agents and gives each a sub-task; any agent can resume after an
interruption; a new coder started because of a review immediately sees what the reviewer
found and what the previous coder did. The database is the source of truth, so a crashed run
is resumed from recorded facts, not LLM memory. The INTENT → … → DELIVER phase workflow is
one optional way to use the board (`TaskState.advance`), not a requirement — use the board
alone if you bring your own flow.

## Core objects

| Object | Role |
|---|---|
| `Board` | SQLite store: `tasks`, `events` (append-only), `findings`, `plan_items`, `working_state`. |
| `AgentView` | One agent's scoped handle: post, query, typed shortcuts, `handoff()`, `briefing()`. Read scope depends on role. |
| `TaskState` | Small serialisable state (`task_id`, `db_path`, …) plus the optional phase workflow. |
| `BoardTools` | `board_query` / `board_post` / `board_open_findings` for LLM tool use, plus JSON schemas. |

Guarantees enforced in SQL: `tasks.user_prompt` cannot be updated, `events` cannot be updated or deleted.

## Handoff-board usage (the primary mode)

```python
from ideagent_board_state import TaskState

state = TaskState.create("add retry to the sync client", "board.db",
                         orchestrator_thread_id="bb99b0d4-...")
orch = state.agent("orchestrator")

# orchestrator mirrors its todo list onto the board (idempotent; deepagents
# statuses pending / in_progress / completed map to todo / doing / done)
state.sync_plan([{"content": "wrap send() with retry", "status": "in_progress"},
                 {"content": "add tests", "status": "pending"}])

# assign a sub-task to an agent (recorded as an ASSIGNMENT event)
item = state.board.list_plan_items(state.task_id)[0]
state.board.assign(state.task_id, item.id, "coder-1")

coder = state.agent("coder-1", "coder")
coder.file_changed("sync.py", "modified", "wrapped send() with retry")
coder.handoff(done=["wrapped send()"], remaining=["tests"],
              open_questions=["which backoff?"])     # written when it finishes/stops

# the next agent's briefing leads with its assignment, the latest handoffs,
# the newest review round's findings, resolved findings, and file changes
print(state.agent("coder-2", "coder").briefing())

# orchestrator restart after a crash: find the task and resume exactly
task = state.board.find_task(thread_id="bb99b0d4-...")
print(state.resume_summary())        # phase, review_round, open items + assignees,
                                     # each agent's last event/handoff, open findings count
```

### Versioned working state (no transcripts)

`state.save_working_state(scratch={...})` appends a new version to the `working_state`
table (old versions kept; `state.working_state()` reads the latest). A snapshot holds
phase, todos, assignments, the last handoff notes, and a small key/value scratch area.
It never stores message history — LangGraph's checkpointer already has that, and the goal
is to avoid re-reading transcripts.

### Resume after a restart

`TaskState.open(task_id, "board.db")` rebuilds the state; `state.resume_summary()` gives the
orchestrator everything needed to continue: `phase`, `review_round`, items not yet done
(with `assignee` and `status`), each agent's `last_event` and `last_handoff`, and the
`open_findings_count`.

## Optional phase workflow

```python
from ideagent_board_state import TaskState, Phase, BoardTools

state = TaskState.create("add retry to the sync client", "board.db")
orch  = state.agent("orchestrator")

state.advance(Phase.DISCOVERY)
state.agent("explorer", "discovery").note("sync.py owns the HTTP client")

state.advance(Phase.RISK); orch.risk("retrying non-idempotent POSTs", "high")
state.advance(Phase.PLAN)
state.board.add_plan_item(state.task_id, agent="orchestrator", title="Add retry wrapper")
state.advance(Phase.CONFIRM)            # human gate here
state.advance(Phase.BUILD)

coder = state.agent("coder-1", "coder")
coder.file_changed("sync.py", "modified", "wrapped send() with retry")
coder.tool_call("ruff", {}, "clean", kind="check", ok=True)

state.advance(Phase.REVIEW)             # review_round becomes 1
state.agent("safety", "reviewer").add_finding(
    "safety", "retries non-idempotent POST", severity="high", file="sync.py", line=42)

state.route_after_review()              # -> Phase.FIX (or DELIVER / ESCALATED after round 3)
print(coder.briefing())                 # assignment, handoffs, findings, files, plan
print(state.report_data())              # grounded delivery facts
```

The phase graph is pluggable: pass `transitions={Phase.INTENT: {Phase.DONE}, ...}` to
`TaskState(...)` (default is `TRANSITIONS` in `state.py`) to define your own flow, or skip
`advance()` entirely and use the board as a plain scratch board. `to_dict()`/`from_dict()`
round-trip a custom graph.

## LangGraph sketch (untested)

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph, END
from langgraph.types import interrupt
from ideagent_board_state import TaskState, Phase

@dataclass
class GraphState:
    task: TaskState

def confirm(s: GraphState):
    ok = interrupt({"plan": [i.title for i in s.task.agent("o").plan()]})
    s.task.advance(Phase.BUILD if ok else Phase.PLAN)
    return s

def review_router(s: GraphState) -> str:
    return s.task.route_after_review().value      # "fix" | "deliver" | "escalated"
```

## Roles and scopes

Every role reads the whole board — including handoffs — so any agent can resume from what
any other agent left behind. Pass `read_types=[...]` to `state.agent(...)` to narrow one agent.
LLM agents can write notes, decisions, risks, file changes, **handoffs**, tool calls, messages,
plan items and findings (via `BoardTools`: `board_post`, `board_add_plan_item`, `board_set_item`,
`board_add_finding`, `board_resolve_finding`). Phase changes, user confirmation, assignment and
delivery are code-only, so no agent can skip the human gate.

## Public API (handoff features)

- `AgentView.handoff(done, remaining="", open_questions="") -> Event` — `EventType.HANDOFF`, readable by every role (`view.query(["handoff"])`, latest ones in `briefing()`) and LLM-postable by every role via `BoardTools.post("handoff", {...})`.
- `BoardTools.query(type=None, limit=20, since_id=0)` — no args: latest event per agent and type plus every file change; with a type: that type's newest events; with `since_id`: everything after that id.
- `AgentView.briefing(max_chars=4000) -> str` — sections ordered assignment → latest handoffs → latest-round findings → resolved findings → open findings → files changed → plan → decisions; trimmed least-relevant-first under `max_chars`.
- `Board.assign(task_id, item_id, agent, *, assigned_by="orchestrator") -> PlanItem`; `Board.assignments(task_id, agent=None)`.
- `Board.find_task(*, thread_id=...)` / `Board.list_tasks(..., thread_id=...)`.
- `TaskState.resume_summary()` / `Board.resume_data(task_id)`.
- `TaskState.sync_plan(items)` / `Board.sync_plan(task_id, items)` — idempotent; `pending`/`in_progress`/`completed` → `todo`/`doing`/`done`.
- `TaskState.save_working_state(...)` / `TaskState.working_state(version=None)` / `Board.get_working_state` / `Board.list_working_state_versions` — versioned snapshots, latest wins.
- `TaskState(transitions=...)` — injectable phase graph; `TRANSITIONS` remains the default.

## Installing from a local path (e.g. in langagent)

```bash
pip install -e /Users/sandro/PycharmProjects/ideagent-board-state          # editable
# or, non-editable:
pip install /Users/sandro/PycharmProjects/ideagent-board-state
# in pyproject.toml:
#   dependencies = ["ideagent-board-state @ file:///Users/sandro/PycharmProjects/ideagent-board-state"]
```

Dev/test: `pip install -e "/Users/sandro/PycharmProjects/ideagent-board-state[dev]"` then `pytest`.

## Planned (not in this release)

Write limits per role, a second confirmation step, more finding categories, a `deferred`
finding status, per-agent token budgets for briefings, and a CLI to tail a task.
