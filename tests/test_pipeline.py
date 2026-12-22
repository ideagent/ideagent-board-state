"""End-to-end pipeline: user prompt -> orchestrator -> discovery -> report -> code.

Each step prints what landed in the database, so run with:
    pytest tests/test_pipeline.py -s
to see the full flow and the DB contents after every step.
"""
import json

from ideagent_board_state import EventType, Phase, TaskState


def dump_db(state: TaskState, label: str) -> None:
    """Print every table's rows for this task."""
    conn = state.board._conn
    print(f"\n{'=' * 72}\nDB DUMP — {label}\n{'=' * 72}")
    t = conn.execute(
        "SELECT id, phase, review_round, status, user_prompt FROM tasks WHERE id=?",
        (state.task_id,)).fetchone()
    print(f"tasks: id={t['id']} phase={t['phase']} review_round={t['review_round']} "
          f"status={t['status']}\n  user_prompt={t['user_prompt']!r}")
    for table in ("events", "findings", "plan_items", "working_state"):
        rows = conn.execute(
            f"SELECT * FROM {table} WHERE task_id=? ORDER BY rowid", (state.task_id,)
        ).fetchall()
        print(f"{table} ({len(rows)} rows):")
        for r in rows:
            d = dict(r)
            for col in ("payload_json", "todos_json", "assignments_json",
                        "handoffs_json", "scratch_json", "meta_json"):
                if col in d:
                    d[col.replace("_json", "")] = json.loads(d.pop(col))
            print(f"  {d}")


def test_full_pipeline_user_prompt_to_code(tmp_path):
    db = str(tmp_path / "pipeline.db")

    # STEP 1 — the user prompt arrives; the orchestrator creates the task on the board.
    state = TaskState.create("add retry to the sync client", db,
                             orchestrator_thread_id="thread-1")
    orch = state.agent("orchestrator", "orchestrator")
    print("\n### STEP 1: user prompt -> orchestrator creates the task")
    print(f"phase={state.phase.value}  user_prompt={state.user_prompt!r}")
    print("orchestrator briefing sees the verbatim prompt:")
    print(orch.briefing())
    dump_db(state, "step 1: task created (phase=intent)")
    assert state.phase is Phase.INTENT

    # STEP 2 — orchestrator moves to DISCOVERY and delegates to the discovery agent.
    state.advance(Phase.DISCOVERY)
    item = state.board.add_plan_item(state.task_id, agent="orchestrator",
                                     title="explore the sync client")
    state.board.assign(state.task_id, item.id, "discovery-1")
    disc = state.agent("discovery-1", "discovery")
    print("\n### STEP 2: orchestrator -> discovery (plan item + assignment)")
    print("discovery agent's briefing (no verbatim user prompt for non-orchestrator):")
    print(disc.briefing())
    dump_db(state, "step 2: discovery assigned (phase=discovery)")
    assert "USER REQUEST" not in disc.briefing()
    assert "explore the sync client" in disc.briefing()

    # STEP 3 — discovery explores, then posts its end report as a HANDOFF event.
    disc.note("sync.py owns the HTTP client")
    disc.note("send() is called from 3 places")
    disc.handoff(done=["explored sync.py", "mapped call sites"],
                 remaining=["pick a backoff strategy"],
                 open_questions=["which backoff?"])
    print("\n### STEP 3: discovery end report posted (handoff event)")
    dump_db(state, "step 3: discovery report in the events table")

    # STEP 4 — back in the orchestrator: read the discovery report FROM THE DATABASE,
    # not from memory. Plan the work based on it.
    state.advance(Phase.RISK)
    orch.risk("retrying non-idempotent POSTs", "high", "add idempotency key")
    state.advance(Phase.PLAN)
    reports = state.board.latest_handoffs(state.task_id, agent="discovery-1")
    print("\n### STEP 4: orchestrator reads the discovery report from the DB")
    print(json.dumps([e.to_dict() for e in reports], indent=2, default=str))
    assert reports[0].payload["done"] == ["explored sync.py", "mapped call sites"]
    assert reports[0].payload["open_questions"] == ["which backoff?"]
    dump_db(state, "step 4: risk + plan from the report (phase=plan)")

    # STEP 5 — orchestrator confirms and delegates to the coder.
    state.advance(Phase.CONFIRM)
    state.advance(Phase.BUILD)
    code_item = state.board.add_plan_item(state.task_id, agent="orchestrator",
                                          title="wrap send() with retry")
    state.board.assign(state.task_id, code_item.id, "coder-1")
    coder = state.agent("coder-1", "coder")
    print("\n### STEP 5: orchestrator -> coder (briefing carries discovery notes + handoff)")
    print(coder.briefing())
    dump_db(state, "step 5: coder assigned (phase=build)")
    b = coder.briefing()
    assert "sync.py owns the HTTP client" in b          # discovery note visible
    assert "HANDOFF from discovery-1" in b             # discovery report visible
    assert "wrap send() with retry" in b                # assignment visible

    # STEP 6 — coder does the work, records checks/files, hands off.
    coder.file_changed("sync.py", "modified", "wrapped send() with retry")
    coder.tool_call("pytest", {}, "ok", kind="check", ok=True)
    coder.set_item(code_item.id, "done")
    coder.handoff(done=["wrapped send() with retry"], remaining=["add tests"])
    print("\n### STEP 6: coder finished — final state")
    dump_db(state, "step 6: coder done (phase=build)")

    # Ground truth: everything the run did is in the DB.
    events = state.board.query(state.task_id, limit=1000)
    types = [e.type for e in events]
    assert types.count(EventType.HANDOFF.value) == 2       # discovery + coder reports
    assert types.count(EventType.DISCOVERY_NOTE.value) == 2
    assert types.count(EventType.ASSIGNMENT.value) == 2
    assert types.count(EventType.PHASE_CHANGE.value) == 5
    assert state.board.files_changed(state.task_id)[0]["file"] == "sync.py"
    assert state.resume_summary()["phase"] == Phase.BUILD.value
    # the whole flow survives a "restart": reopen from disk
    state.close()
    reopened = TaskState.open(state.task_id, db)
    assert reopened.phase is Phase.BUILD
    assert reopened.board.latest_handoffs(reopened.task_id, agent="discovery-1")
