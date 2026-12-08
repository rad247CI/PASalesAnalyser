"""Calls after a CRM sale are On Board, and need no AI review or tool analysis.

A call sequence is Sales Enquiry or Win Back, then any Sales Follow Ups, then On Board. Once the CRM records a
sale on a lead, every later conversation on the same lead ID must be On Board. The sale is either:
  - the lead's DateSold, for conversations on a later (Sydney) day (DateSold has no time, so a
    conversation on the sale day itself is not assumed to be after it); or
  - an earlier conversation on the lead that was sold on the call (HasSale = 1 with SaleAfterCall = 0).
A conversation the CRM marks SaleAfterCall = 1 (the sale is still to come) is never On Board.
Calls with no lead ID are left to the AI review.
"""
from sqlalchemy import and_, func, or_, select

from .db import calls
from .localtime import local_date

ON_BOARD = "On Board"


def prior_sale(conn, call_id):
    """Why this conversation must be On Board (a short reason), or None if no earlier CRM sale."""
    me = conn.execute(select(calls.c.lead_id, calls.c.started_at).where(calls.c.call_id == call_id)).first()
    if me is None or not me.lead_id or me.started_at is None:
        return None
    mine = conn.execute(select(calls.c.sale_after_call).where(
        or_(calls.c.conversation_id == call_id, calls.c.call_id == call_id))).scalars().all()
    if 1 in mine:
        return None                                     # the CRM says the sale came after this call
    sold_on = conn.execute(select(func.max(calls.c.date_sold)).where(calls.c.lead_id == me.lead_id)).scalar()
    if sold_on is not None and local_date(me.started_at) > sold_on.date():
        return f"CRM sale on {sold_on:%d %b %Y}, before this call"
    on_call = conn.execute(select(func.min(calls.c.started_at)).where(and_(
        calls.c.lead_id == me.lead_id, calls.c.started_at < me.started_at,
        or_(calls.c.conversation_id.is_(None), calls.c.conversation_id != call_id),
        calls.c.has_sale == 1, calls.c.sale_after_call == 0))).scalar()
    if on_call is not None:
        return f"CRM sale on the call of {local_date(on_call):%d %b %Y}"
    return None


# A later sales call within this many days of an AI "Committed" with no CRM sale means the call really
# ended with a next step (Follow Up); a longer gap means the matter went quiet (No Commitment).
# 21 days: in Ryan's data a lead's next conversation comes steadily for about three weeks, then falls away.
FOLLOW_UP_DAYS = 21
SELLING = ("Sales Enquiry", "Sales Follow Up", "Win Back")


def has_crm_data(conn):
    """Whether any imported call carries CRM sale data. PA's call export has none."""
    return conn.execute(select(calls.c.call_id).where(
        or_(calls.c.has_sale.isnot(None), calls.c.sale_after_call.isnot(None))).limit(1)).first() is not None


def committed_checks(conn):
    """Every AI review of Committed (as the AI gave it) that the CRM does not back with a sale on the lead,
    with the prospect's next conversation (same lead, or same number when there is no lead ID).

    Each item: call_id, started_at, evidence, row_id (the review row), verdict ("supported",
    "contradicted" or "unknown"), and for a next conversation its call_id, started_at, purpose,
    purpose_evidence and the gap in days. Contradicted means the next conversation was still selling.
    """
    from .db import classifications, is_first_in_conversation, latest
    if not has_crm_data(conn):
        return []      # with no CRM data at all, a missing sale says nothing, so the AI review stands
    c = latest(classifications)
    rows = conn.execute(select(calls.c.call_id, calls.c.lead_id, calls.c.phone_hash, calls.c.started_at,
                               c.c.id.label("row_id"), c.c.outcome, c.c.ai_outcome, c.c.evidence, c.c.purpose,
                               c.c.purpose_evidence)
                        .select_from(calls.outerjoin(c, c.c.call_id == calls.c.call_id))
                        .where(calls.c.transcript.isnot(None), is_first_in_conversation())
                        .order_by(calls.c.started_at)).mappings().all()
    sold = set(conn.execute(select(func.coalesce(calls.c.conversation_id, calls.c.call_id)).where(
        or_(calls.c.has_sale == 1, calls.c.sale_after_call == 1))).scalars())

    def key(r):
        return ("lead", r["lead_id"]) if r["lead_id"] else (("phone", r["phone_hash"]) if r["phone_hash"] else None)
    by_prospect = {}
    for r in rows:
        if key(r):
            by_prospect.setdefault(key(r), []).append(r)
    found = []
    for r in rows:
        if (r["ai_outcome"] or r["outcome"]) != "Committed" or r["call_id"] in sold or r["purpose"] == ON_BOARD:
            continue
        later = [x for x in by_prospect.get(key(r), []) if x["started_at"] and r["started_at"]
                 and x["started_at"] > r["started_at"]]
        item = {"call_id": r["call_id"], "started_at": r["started_at"], "evidence": r["evidence"],
                "row_id": r["row_id"], "verdict": "unknown", "next_call_id": None}
        if later:
            nxt = later[0]
            item.update(next_call_id=nxt["call_id"], next_started_at=nxt["started_at"], next_purpose=nxt["purpose"],
                        next_evidence=nxt["purpose_evidence"],
                        gap_days=(nxt["started_at"] - r["started_at"]).total_seconds() / 86400)
            item["verdict"] = ("supported" if nxt["purpose"] == ON_BOARD
                               else "contradicted" if nxt["purpose"] in SELLING else "unknown")
        found.append(item)
    return found


def correct_committed(conn):
    """Correct AI Committed reviews the next conversation contradicts, and undo corrections that no longer
    apply. The AI's own answer is kept in ai_outcome, with a note in outcome_note. Returns the number corrected."""
    from .db import classifications
    # start from the AI's own answers, so a correction that no longer applies is undone
    conn.execute(classifications.update().where(classifications.c.ai_outcome.isnot(None))
                 .values(outcome=classifications.c.ai_outcome, ai_outcome=None, outcome_note=None))
    corrected = 0
    for item in committed_checks(conn):
        if item["verdict"] == "contradicted":
            follow = item["gap_days"] <= FOLLOW_UP_DAYS
            outcome = "Follow Up" if follow else "No Commitment"
            note = (f"Corrected from Committed: no CRM sale, and the next call ({local_date(item['next_started_at']):%d %b %Y}, "
                    f"{item['gap_days']:.0f} days later) was a {item['next_purpose']}, "
                    f"{'within' if follow else 'more than'} {FOLLOW_UP_DAYS} days")
            conn.execute(classifications.update().where(classifications.c.id == item["row_id"]).values(
                outcome=outcome, ai_outcome="Committed", outcome_note=note))
            corrected += 1
    return corrected
