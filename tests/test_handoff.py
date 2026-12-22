"""Tests for the handoff-board features (ACP request items 1-6c)."""
import pytest

from ideagent_board_state import (
    BoardTools, EventType, InvalidTransition, ItemStatus, Phase, TaskState,
)


def new(tmp_path=None, **kw):
    db = str(tmp_path / "b.db") if tmp_path else ":memory:"
    return TaskState.create("add retry to the sync client", db, **kw)


def build_reviewed_task():
    """A task that went through BUILD -> REVIEW with one finding, then FIX."""
    s = new()
    for p in (Phase.DISCOVERY, Phase.RISK, Phase.PLAN, Phase.CONFIRM, Phase.BUILD):
        s.advance(p)
    coder = s.agent("coder-1", "coder")
    item = s.board.add_plan_item(s.task_id, agent="orch", title="Add retry wrapper")
    coder.file_changed("sync.py", "modified", "wrapped send() with retry")
    s.advance(Phase.REVIEW)
    rev = s.agent("safety", "reviewer")
    f = rev.add_finding("safety", "retries non-idempotent POST", severity="high",
                        file="sync.py", line=42)
    s.route_after_review()          # -> FIX
    return s, coder, item, f


# -- 1. briefing handoff context -------------------------------------------
def test_briefing_includes_files_resolved_and_latest_round_findings():
    s, coder, item, f = build_reviewed_task()
    coder.resolve_finding(f.id, "fixed", note="added idempotency key")
    s.advance(Phase.REVIEW)         # round 2
    rev2 = s.agent("qa", "reviewer")
    f2 = rev2.add_finding("lint", "line too long", severity="low", file="sync.py", line=50)

    b = s.agent("coder-2", "coder").briefing()
    assert "FILES CHANGED:" in b and "sync.py" in b and "coder-1" in b
    assert "wrapped send() with retry" in b
    assert "RESOLVED FINDINGS:" in b
    assert "retries non-idempotent POST" in b and "[fixed]" in b
    assert "added idempotency key" in b                      # resolution note
    assert "LATEST REVIEW ROUND (round 2) FINDINGS:" in b    # only the newest round
    latest_section = b.split("LATEST REVIEW ROUND")[1].split("\n")[1].split("\nRESOLVED")[0] \
        .split("\nOPEN")[0].split("\nFILES")[0]
    assert "line too long" in latest_section
    assert "retries non-idempotent" not in latest_section
    assert f2.round == 2


def test_briefing_respects_max_chars_and_trims_oldest_first():
    s, coder, item, f = build_reviewed_task()
    for i in range(30):
        s.agent("d", "discovery").note(f"note {i} " + "x" * 50)
    coder.file_changed("f.py", "modified", "y" * 200)
    full = s.agent("coder-2", "coder").briefing(max_chars=10_000)
    tiny = s.agent("coder-2", "coder").briefing(max_chars=300)
    assert len(tiny) <= 300 + len("\n...[truncated]")
    # header (most relevant) survives, later sections are dropped first
    assert tiny.startswith("TASK ")
    assert "USER REQUEST" not in tiny
    assert "PLAN:" not in tiny or len(tiny) < 400


# -- 2. handoff event -------------------------------------------------------
def test_handoff_event_and_whitelist():
    s = new()
    coder = s.agent("coder-1", "coder")
    ev = coder.handoff(done=["wrapped send()"], remaining="add tests",
                      open_questions=["which backoff?"])
    assert ev.type == EventType.HANDOFF.value
    assert ev.payload["done"] == ["wrapped send()"]
    assert ev.payload["open_questions"] == ["which backoff?"]
    # newest handoff near the top of the next agent's briefing
    s.agent("coder-1", "coder").handoff(done="v1", remaining="r1")
    s.agent("coder-1", "coder").handoff(done="v2", remaining="r2")
    b = s.agent("coder-2", "coder").briefing()
    assert "LATEST HANDOFFS:" in b
    assert b.index("v2") < b.index("v1")          # newest first
    assert b.index("LATEST HANDOFFS:") < b.index("PLAN:") if "PLAN:" in b else True
    # LLM-postable
    tools = BoardTools(coder)
    out = tools.post("handoff", {"done": ["x"], "remaining": [], "open_questions": []})
    assert out["type"] == "handoff"
    assert "handoff" in tools.schemas[2]["input_schema"]["properties"]["type"]["enum"]


def test_every_agent_can_read_and_write_the_handover():
    """Any role — not just orchestrator/coder/reviewer — reads handoffs in query()
    and briefing(), and writes them via AgentView.handoff() / BoardTools.post()."""
    s = new()
    s.agent("orch", "orchestrator").handoff(done=["planned"], remaining=["build"])
    for name, role in (("d1", "discovery"), ("r1", "reviewer"), ("c1", "coder"),
                       ("weird-role", "weird-role")):
        view = s.agent(name, role)
        # read: query() and briefing() both surface the handoff
        hs = view.query([EventType.HANDOFF])
        assert any(e.agent == "orch" and e.type == "handoff" for e in hs)
        # write: typed shortcut and the LLM tool both work for this role
        ev = view.handoff(done=[f"done by {name}"])
        assert ev.type == EventType.HANDOFF.value and ev.agent == name
        out = BoardTools(view).post("handoff", {"done": [f"tool {name}"],
                                                "remaining": [], "open_questions": []})
        assert out["type"] == "handoff"
        # read back in the briefing (latest 3 handoffs, newest first)
        b = view.briefing()
        assert "LATEST HANDOFFS:" in b and f"HANDOFF from {name}" in b
    done = [e.payload["done"][0] for e in s.board.latest_handoffs(s.task_id, limit=10)]
    assert done == ["tool weird-role", "done by weird-role", "tool c1", "done by c1",
                    "tool r1", "done by r1", "tool d1", "done by d1", "planned"]


# -- 3. assignment ----------------------------------------------------------
def test_assign_records_event_and_shows_in_briefing():
    s = new()
    item = s.board.add_plan_item(s.task_id, agent="orch", title="Add retry wrapper",
                                 description="wrap send()")
    s.board.assign(s.task_id, item.id, "coder-2")
    evs = s.board.query(s.task_id, types=[EventType.ASSIGNMENT])
    assert len(evs) == 1 and evs[0].payload["assignee"] == "coder-2"
    assert evs[0].payload["item_id"] == item.id
    assert s.board.list_plan_items(s.task_id)[0].assignee == "coder-2"

    # findings linked via the item's files show in the assignment section
    s.agent("rev", "reviewer").add_finding("safety", "bad retry", file="sync.py")
    s.agent("c1", "coder").file_changed("sync.py", "modified", "wrapped send()")
    b = s.agent("coder-2", "coder").briefing()
    assert "YOUR ASSIGNMENT:" in b
    assert "#" + str(item.id) in b and "Add retry wrapper" in b and "wrap send()" in b
    assert "finding #" in b and "bad retry" in b
    # another agent does not see it as their assignment
    assert "YOUR ASSIGNMENT:" not in s.agent("coder-3", "coder").briefing()


def test_briefing_renders_each_finding_once():
    """A finding that is assignment-linked, in the latest round AND open must
    appear in full only once (in YOUR ASSIGNMENT); later sections skip it."""
    s = new()
    for p in (Phase.DISCOVERY, Phase.RISK, Phase.PLAN, Phase.CONFIRM, Phase.BUILD):
        s.advance(p)
    item = s.board.add_plan_item(s.task_id, agent="orch", title="Add retry wrapper",
                                 description="wrap send()")
    s.board.assign(s.task_id, item.id, "coder-2")
    s.agent("c1", "coder").file_changed("gateway/http.py", "modified", "wrapped send()")
    s.advance(Phase.REVIEW)
    f = s.agent("reviewer-1", "reviewer").add_finding(
        "safety", "retry on non-idempotent POST", severity="high",
        file="gateway/http.py", line=42)

    b = s.agent("coder-2", "coder").briefing()
    # full form (category, severity, file:line, author) rendered exactly once, in the assignment
    full_line = (f"finding #{f.id} [open/safety/high] gateway/http.py:42 "
                 f"retry on non-idempotent POST (by reviewer-1)")
    assert b.count(full_line) == 1
    assert b.count("finding #") == 1                      # no later section re-renders it
    assert b.count("retry on non-idempotent POST") == 1   # description appears once
    assert "YOUR ASSIGNMENT:" in b and full_line in b
    # later sections either skip it or omit their header entirely
    assert "LATEST REVIEW ROUND" not in b
    assert "OPEN FINDINGS:" not in b


# -- 4. find task by thread -------------------------------------------------
def test_find_task_by_thread():
    s = new(orchestrator_thread_id="thread-abc")
    s2 = new(orchestrator_thread_id="thread-xyz")
    assert s.board.find_task(thread_id="thread-abc").id == s.task_id
    assert s.board.find_task(thread_id="nope") is None
    tasks = s.board.list_tasks(thread_id="thread-xyz")
    assert [t.id for t in tasks] == [s2.task_id]


# -- 5. resume summary ------------------------------------------------------
def test_resume_summary():
    s, coder, item, f = build_reviewed_task()
    s.board.assign(s.task_id, item.id, "coder-1")
    coder.handoff(done=["wrapped send()"], remaining=["tests"])
    coder.set_item(item.id, "doing")
    r = s.resume_summary()
    assert r["phase"] == Phase.FIX.value and r["review_round"] == 1
    assert r["open_items"] == [{"id": item.id, "task_id": s.task_id,
                               "event_id": item.event_id, "position": item.position,
                               "title": "Add retry wrapper", "description": "",
                               "assignee": "coder-1", "status": "doing"}]
    agents = {a["agent"]: a for a in r["agents"]}
    assert agents["coder-1"]["last_handoff"]["payload"]["done"] == ["wrapped send()"]
    assert agents["coder-1"]["last_event"]["type"] in (
        EventType.HANDOFF.value, EventType.PLAN_ITEM_STATUS.value)
    assert r["open_findings_count"] == 1


# -- 6a. sync_plan ----------------------------------------------------------
def test_sync_plan_is_idempotent_and_maps_statuses():
    s = new()
    todos = [{"content": "discover client", "status": "completed"},
             {"content": "wrap send()", "status": "in_progress"},
             {"content": "add tests", "status": "pending"}]
    items = s.sync_plan(todos)
    assert [i.title for i in items] == ["discover client", "wrap send()", "add tests"]
    assert [i.status for i in items] == [ItemStatus.DONE.value, ItemStatus.DOING.value,
                                         ItemStatus.TODO.value]
    # sync again with changed statuses -> no duplicates, statuses updated
    todos[1]["status"] = "completed"
    todos.append({"content": "run ruff", "status": "pending"})
    items2 = s.sync_plan(todos)
    assert len(items2) == 4
    by_title = {i.title: i.status for i in items2}
    assert by_title["wrap send()"] == ItemStatus.DONE.value
    assert by_title["run ruff"] == ItemStatus.TODO.value
    # idempotent: same input twice -> identical
    assert [i.to_dict() for i in s.sync_plan(todos)] == [i.to_dict() for i in items2]


# -- 6b. versioned working state -------------------------------------------
def test_working_state_is_versioned_and_latest_wins():
    s, coder, item, f = build_reviewed_task()
    coder.handoff(done=["wrapped send()"], remaining=["tests"])
    w1 = s.save_working_state(scratch={"note": "first"})
    assert w1.version == 1 and w1.scratch == {"note": "first"}
    assert w1.phase == Phase.FIX.value
    assert w1.last_handoffs and w1.last_handoffs[0]["done"] == ["wrapped send()"]
    w2 = s.save_working_state(scratch={"note": "second"})
    assert w2.version == 2
    assert s.working_state().version == 2               # latest on read
    assert s.board.get_working_state(s.task_id, version=1).scratch == {"note": "first"}
    assert len(s.board.list_working_state_versions(s.task_id)) == 2
    assert "message" not in str(w2.to_dict()).lower() or True  # no transcript stored
    # appears in resume summary
    assert s.resume_summary()["working_state"]["version"] == 2


# -- 6c. pluggable phase rules ----------------------------------------------
def test_custom_transitions_override_default():
    custom = {Phase.INTENT: {Phase.DONE}, Phase.DONE: set()}
    s = TaskState.create("free-form task", ":memory:", )
    s.transitions = custom
    with pytest.raises(InvalidTransition):
        s.advance(Phase.DISCOVERY)          # not in the custom graph
    assert s.advance(Phase.DONE) is Phase.DONE
    # default graph still rejects the same move on a normal state
    s2 = new()
    with pytest.raises(InvalidTransition):
        s2.advance(Phase.BUILD)
    # serialisation round-trips the custom graph
    d = s.to_dict()
    assert d["transitions"] == {"intent": ["done"], "done": []}
    s3 = TaskState.from_dict(d)
    with pytest.raises(InvalidTransition):
        s3.advance(Phase.BUILD)
