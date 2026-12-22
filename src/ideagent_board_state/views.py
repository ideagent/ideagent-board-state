"""Role-scoped access to the board for a single agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from .models import (
    Event, EventType as E, Finding, FindingCategory, FindingStatus, ItemStatus,
    PlanItem, Severity,
)
from .store import Board

# Which event types each role may READ. None = everything.
# Every role reads the whole board; narrow one agent with read_types=[...].
DEFAULT_READ_SCOPES: dict[str, set[E] | None] = {}


@dataclass
class AgentView:
    """What one agent sees and can do. Cheap to create, holds no state of its own."""
    board: Board
    task_id: str
    agent: str
    role: str = "orchestrator"
    thread_id: str | None = None
    read_types: Iterable[E] | None = field(default=None)

    def _allowed(self) -> set[E] | None:
        if self.read_types is not None:
            return set(self.read_types)
        return DEFAULT_READ_SCOPES.get(self.role)   # unknown role -> full read

    # -- generic ----------------------------------------------------------
    def post(self, type_: E | str, payload: dict[str, Any], *,
             parent_id: int | None = None, thread: bool = False) -> Event:
        return self.board.post(self.task_id, type_, payload, agent=self.agent,
                               role=self.role, parent_id=parent_id,
                               thread_id=self.thread_id if thread else None)

    def query(self, types: Iterable[E | str] | None = None, **kw: Any) -> list[Event]:
        allowed = self._allowed()
        if allowed is not None:
            wanted = {E(getattr(t, "value", t)) for t in types} if types else allowed
            types = wanted & allowed
        return self.board.query(self.task_id, types=types, **kw)

    # -- typed shortcuts --------------------------------------------------
    def note(self, text: str, **extra: Any) -> Event:
        return self.post(E.DISCOVERY_NOTE, {"text": text, **extra})

    def decide(self, summary: str, rationale: str = "") -> Event:
        """Short 'chose X because Y'. Store rationale, not raw reasoning."""
        return self.post(E.DECISION, {"summary": summary, "rationale": rationale})

    def risk(self, description: str, severity: Severity | str = "medium",
             mitigation: str = "") -> Event:
        return self.post(E.RISK, {"description": description,
                                  "severity": getattr(severity, "value", severity),
                                  "mitigation": mitigation})

    def tool_call(self, name: str, args: dict[str, Any] | None = None,
                  result: Any = None, *, kind: str = "action", ok: bool | None = None) -> Event:
        """kind='check' marks lint/test/typecheck runs so the report can list them."""
        return self.post(E.TOOL_CALL, {"tool": name, "args": args or {},
                                       "result": result, "kind": kind, "ok": ok})

    def file_changed(self, file: str, action: str = "modified", summary: str = "") -> Event:
        return self.post(E.FILE_CHANGED, {"file": file, "action": action, "summary": summary})

    def add_finding(self, category: FindingCategory | str, description: str, **kw: Any) -> Finding:
        return self.board.add_finding(self.task_id, agent=self.agent,
                                      category=category, description=description, **kw)

    def resolve_finding(self, finding_id: int, status: FindingStatus | str = "fixed",
                        note: str = "") -> Finding:
        return self.board.set_finding_status(finding_id, status, agent=self.agent, note=note)

    def open_findings(self, **kw: Any) -> list[Finding]:
        return self.board.list_findings(self.task_id, status="open", **kw)

    def plan(self, status: ItemStatus | str | None = None) -> list[PlanItem]:
        return self.board.list_plan_items(self.task_id, status)

    def set_item(self, item_id: int, status: ItemStatus | str, note: str = "") -> PlanItem:
        return self.board.set_plan_item_status(item_id, status, agent=self.agent, note=note)

    def handoff(self, done: str | list[str], remaining: str | list[str] = "",
                open_questions: str | list[str] = "") -> Event:
        """Write a handoff when this agent finishes or stops. The newest relevant
        handoff shows near the top of the next agent's briefing."""
        norm = lambda v: list(v) if isinstance(v, (list, tuple)) else ([v] if v else [])
        return self.post(E.HANDOFF, {"done": norm(done), "remaining": norm(remaining),
                                     "open_questions": norm(open_questions)})

    # -- briefing ---------------------------------------------------------
    def _fmt_handoff(self, e: Event, prefix: str = "  ") -> list[str]:
        p = e.payload
        out = [f"{prefix}HANDOFF from {e.agent} (event #{e.id}):"]
        for label, key in (("done", "done"), ("remaining", "remaining"),
                           ("open questions", "open_questions")):
            vals = p.get(key) or []
            if vals:
                out.append(f"{prefix}  {label}: " + "; ".join(str(v) for v in vals))
        return out

    def briefing(self, max_chars: int = 4000) -> str:
        """Compact text to put in the agent's prompt. It pulls details on demand.

        Sections are ordered most-relevant-first (assignment, latest handoffs,
        reviewer findings, resolved findings, file changes, plan, decisions) and
        trimmed from the end — oldest/least relevant entries drop first — so the
        head of the briefing always survives the max_chars limit. Each finding is
        rendered in full only once, in the most relevant section it belongs to
        (assignment > latest round > resolved > open).

        The verbatim user prompt is shown only to the orchestrator role; other
        agents get their instruction from the orchestrator's task message.
        """
        t = self.board.get_task(self.task_id)
        allowed = self._allowed()
        sections: list[tuple[str, list[str]]] = []
        seen_findings: set[int] = set()   # each finding renders in full only once

        def fmt_finding_full(f: Finding, prefix: str = "  ") -> str:
            loc = f.file or "-"
            if f.line:
                loc += f":{f.line}"
            return (f"{prefix}#{f.id} [{f.status}/{f.category}/{f.severity}] "
                    f"{loc} {f.description} (by {f.agent})")

        header = [f"TASK {t.id} | phase={t.phase} | review_round={t.review_round}"]
        if self.role == "orchestrator":
            header.append(f"USER REQUEST (verbatim): {t.user_prompt}")
        sections.append(("HEADER", header))

        # YOUR ASSIGNMENT — items assigned to this agent, with linked findings
        if allowed is None or E.ASSIGNMENT in allowed or E.PLAN_ITEM in allowed:
            mine = self.board.assignments(self.task_id, agent=self.agent)
            if mine:
                changed_files = {fc.get("file") for fc in self.board.files_changed(self.task_id)}
                lines = ["YOUR ASSIGNMENT:"]
                for i in mine:
                    lines.append(f"  [{i.status}] #{i.id} {i.title}")
                    if i.description:
                        lines.append(f"    desc: {i.description}")
                    for f in self.board.list_findings(self.task_id):
                        if f.id in seen_findings:
                            continue
                        if f.file and f.file in changed_files:
                            lines.append("    finding " + fmt_finding_full(f, prefix="").strip())
                            seen_findings.add(f.id)
                sections.append(("ASSIGNMENT", lines))

        # Latest handoffs (newest first, other agents' most relevant on top)
        if allowed is None or E.HANDOFF in allowed:
            hs = self.board.latest_handoffs(self.task_id, limit=3)
            if hs:
                lines = ["LATEST HANDOFFS:"]
                for e in hs:
                    lines += self._fmt_handoff(e)
                sections.append(("HANDOFFS", lines))

        # Discovery notes, so later agents don't explore again. The newest ones
        # win the budget (half of max_chars); shown oldest first.
        if allowed is None or E.DISCOVERY_NOTE in allowed:
            budget, picked = max_chars // 2, []
            for e in self.query([E.DISCOVERY_NOTE], limit=50, newest_first=True):
                text = e.payload.get("text") or e.payload
                line = f"  - {e.agent}: {text}"
                if len(line) > budget:
                    if not picked:
                        picked.append(line[:budget])
                    break
                picked.append(line)
                budget -= len(line) + 1
            if picked:
                sections.append(("DISCOVERY", ["DISCOVERY:"] + picked[::-1]))

        if allowed is None or E.FINDING in allowed:
            all_f = self.board.list_findings(self.task_id)
            # Reviewer findings from the latest round
            latest_round = max((f.round for f in all_f), default=t.review_round)
            latest = [f for f in all_f if f.round == latest_round and f.id not in seen_findings]
            if latest:
                lines = [f"LATEST REVIEW ROUND (round {latest_round}) FINDINGS:"]
                lines += [fmt_finding_full(f) for f in latest]
                seen_findings.update(f.id for f in latest)
                sections.append(("LATEST_FINDINGS", lines))
            # Findings the previous coder resolved, with status + resolution note
            resolved = [f for f in all_f
                        if f.status != FindingStatus.OPEN.value and f.id not in seen_findings]
            if resolved:
                lines = ["RESOLVED FINDINGS:"]
                status_events = self.query([E.FINDING_STATUS], limit=200)
                for f in resolved:
                    note = ""
                    for e in status_events:
                        if e.payload.get("finding_id") == f.id and e.payload.get("to") == f.status:
                            note = e.payload.get("note", "")
                    loc = f.file or "-"
                    if f.line:
                        loc += f":{f.line}"
                    lines.append(f"  #{f.id} [{f.status}] [{f.category}/{f.severity}] "
                                 f"{loc} {f.description}"
                                 + (f" — {note}" if note else ""))
                    seen_findings.add(f.id)
                sections.append(("RESOLVED_FINDINGS", lines))
            open_fs = [f for f in all_f
                       if f.status == FindingStatus.OPEN.value and f.id not in seen_findings]
            if open_fs:
                lines = ["OPEN FINDINGS:"]
                lines += [f"  #{f.id} [{f.category}/{f.severity}] {f.file or '-'}"
                          f"{':' + str(f.line) if f.line else ''} {f.description}" for f in open_fs]
                seen_findings.update(f.id for f in open_fs)
                sections.append(("OPEN_FINDINGS", lines))

        # Files changed so far, with agent and summary
        if allowed is None or E.FILE_CHANGED in allowed:
            fcs = self.board.files_changed(self.task_id)
            if fcs:
                lines = ["FILES CHANGED:"]
                lines += [f"  {fc.get('file')} ({fc.get('action', 'modified')}) by "
                          f"{fc.get('agent')}: {fc.get('summary', '')}" for fc in fcs]
                sections.append(("FILES", lines))

        if allowed is None or E.PLAN_ITEM in allowed:
            items = self.plan()
            if items:
                lines = ["PLAN:"]
                lines += [f"  [{i.status}] #{i.id} {i.title}"
                          + (f" -> {i.assignee}" if i.assignee else "") for i in items]
                sections.append(("PLAN", lines))

        if allowed is None or E.DECISION in allowed:
            dec = ["DECISIONS:"] + [f"  {e.payload.get('summary')}"
                                    for e in self.query([E.DECISION], limit=5, newest_first=True)]
            if len(dec) > 1:
                sections.append(("DECISIONS", dec))

        # Trim whole sections from the least-relevant (end) first, then hard-cut.
        out_lines = [ln for _, ls in sections for ln in ls]
        out = "\n".join(out_lines)
        while len(out) > max_chars and len(sections) > 1:
            sections.pop()
            out_lines = [ln for _, ls in sections for ln in ls]
            out = "\n".join(out_lines)
        if len(out) > max_chars:
            out = out[: max_chars - 20] + "\n...[truncated]"
        return out
