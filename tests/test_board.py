import sqlite3
import pytest

from ideagent_board_state import (
    EventType, InvalidTransition, Phase, TaskState, BoardTools, get_board,
)


def new(tmp_path=None, **kw):
    db = str(tmp_path / "b.db") if tmp_path else ":memory:"
    return TaskState.create("add retry to the sync client", db, **kw)


def test_user_prompt_is_immutable():
    s = new()
    with pytest.raises(sqlite3.DatabaseError):
        s.board._conn.execute("UPDATE tasks SET user_prompt='x' WHERE id=?", (s.task_id,))
    assert s.user_prompt == "add retry to the sync client"


def test_events_append_only():
    s = new()
    ev = s.agent("orch").post(EventType.DECISION, {"summary": "use tenacity"})
    with pytest.raises(sqlite3.DatabaseError):
        s.board._conn.execute("DELETE FROM events WHERE id=?", (ev.id,))


def test_phase_transitions_are_enforced():
    s = new()
    with pytest.raises(InvalidTransition):
        s.advance(Phase.BUILD)
    s.advance(Phase.DISCOVERY)
    assert s.phase is Phase.DISCOVERY


def test_read_scopes():
    s = new()
    orch, coder = s.agent("orch", "orchestrator"), s.agent("coder1", "coder")
    orch.risk("touches auth")
    orch.decide("use tenacity", "already a dependency")
    types = {e.type for e in coder.query()}
    assert "decision" in types and "risk" in types
    orch.tool_call("pytest", {}, "ok", kind="check", ok=True)
    assert any(e.type == "tool_call" for e in coder.query())      # every role reads all
    narrow = s.agent("c2", "coder", read_types=["decision"])       # opt-in restriction
    assert {e.type for e in narrow.query()} == {"decision"}
    assert any(e.type == "tool_call" for e in orch.query())


def test_review_loop_and_escalation():
    s = new(max_review_rounds=3)
    for p in (Phase.DISCOVERY, Phase.RISK, Phase.PLAN, Phase.CONFIRM, Phase.BUILD):
        s.advance(p)
    rev, coder = s.agent("safety", "reviewer"), s.agent("coder1", "coder")
    s.advance(Phase.REVIEW)
    assert s.review_round == 1
    f = rev.add_finding("safety", "retries on non-idempotent POST", severity="high",
                        file="sync.py", line=42)
    assert f.round == 1 and f.status == "open"
    assert s.route_after_review() is Phase.FIX
    assert [x.id for x in coder.open_findings()] == [f.id]
    # still broken after rounds 2 and 3 -> escalate
    for expected in (Phase.FIX, Phase.ESCALATED):
        s.advance(Phase.REVIEW)
        assert s.route_after_review() is expected
    assert s.review_round == 3 and s.task.status == "escalated"


def test_clean_review_delivers_with_grounded_report():
    s = new()
    for p in (Phase.DISCOVERY, Phase.RISK, Phase.PLAN):
        s.advance(p)
    orch = s.agent("orch")
    item = s.board.add_plan_item(s.task_id, agent="orch", title="add retry wrapper")
    s.advance(Phase.CONFIRM); s.advance(Phase.BUILD)
    coder = s.agent("coder1", "coder")
    coder.file_changed("sync.py", "modified", "wrapped send() with retry")
    coder.set_item(item.id, "done")
    coder.tool_call("ruff", {}, "clean", kind="check", ok=True)
    s.advance(Phase.REVIEW)
    assert s.route_after_review() is Phase.DELIVER
    r = s.report_data()
    assert r["files_changed"][0]["file"] == "sync.py"
    assert r["plan"][0]["status"] == "done"
    assert r["checks"][0]["tool"] == "ruff"
    assert r["open_findings"] == []


def test_state_roundtrip_and_resume_from_disk(tmp_path):
    s = new(tmp_path)
    s.advance(Phase.DISCOVERY)
    s.agent("d", "discovery").note("sync.py owns the client")
    restored = TaskState.from_dict(s.to_dict())
    assert restored.phase is Phase.DISCOVERY
    # simulate process restart
    from ideagent_board_state import store
    store._REGISTRY.clear()
    resumed = TaskState.open(s.task_id, tmp_path / "b.db")
    assert resumed.agent("o").query([EventType.DISCOVERY_NOTE])[0].payload["text"].startswith("sync.py")


def test_tools_block_direct_finding_posts():
    s = new()
    tools = BoardTools(s.agent("coder1", "coder"))
    tools.post("decision", {"summary": "x"})
    with pytest.raises(ValueError):
        tools.post("finding", {})
    assert tools.query("decision")[0]["payload"]["summary"] == "x"


def test_briefing_is_scoped_and_bounded():
    s = new()
    s.board.add_plan_item(s.task_id, agent="orch", title="step one")
    text = s.agent("coder1", "coder").briefing()
    assert "USER REQUEST" not in text and "step one" in text
    assert "USER REQUEST (verbatim): add retry" in s.agent("orchestrator").briefing()
    assert len(s.agent("o").briefing(max_chars=60)) <= 60


def test_tool_query_latest_and_all_file_changes():
    from ideagent_board_state import BoardTools
    s = new()
    c = s.agent("c1", "coder")
    for i in range(30):
        c.note(f"n{i}")
        c.file_changed(f"f{i}.py")
    t = BoardTools(c)
    out = t.query()
    assert [e["payload"]["text"] for e in out if e["type"] == "discovery_note"] == ["n29"]
    assert sum(e["type"] == "file_changed" for e in out) == 30
    assert len(t.query("file_changed")) == 30
    assert len(t.query("discovery_note", limit=5)) == 5


def test_briefing_shares_discovery_notes():
    s = new()
    s.agent("discovery").note("sync.py owns the client")
    assert "sync.py owns the client" in s.agent("coder-1", "coder").briefing()
    s.agent("discovery").note("z" * 9000)
    text = s.agent("coder-1", "coder").briefing()
    assert "DISCOVERY:" in text and len(text) <= 4000


def test_close_board_uncaches_and_reopens(tmp_path):
    from ideagent_board_state import close_board, get_board
    path = str(tmp_path / "t_board.db")
    s = TaskState.create("x", path)
    old = get_board(path)
    assert s.close() is True and close_board(path) is False
    assert get_board(path) is not old and s.user_prompt == "x"
