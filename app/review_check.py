"""Checks on the AI review: did a new prompt change the outcomes, and do the purposes look right?

Every review row keeps its prompt version, and rows from other versions are never deleted, so an
earlier run is always there to compare with.
"""
from collections import Counter

from sqlalchemy import and_, func, or_, select

from .analysis import NO_SALE, OUTCOMES, PURPOSES, SALE_TYPES
from .db import calls, classifications, is_first_in_conversation, latest

NONE = "(none)"
HISTORY = ("No lead ID", "Lead's first conversation", "Lead's later conversation, within 7 days",
           "Lead's later conversation, 8+ days on")


def review_versions(engine):
    """Each prompt version the AI review has been run with, newest first."""
    c = classifications.c
    q = (select(c.prompt_version, func.count(func.distinct(c.call_id)).label("calls"),
                func.min(c.created_at).label("first"), func.max(c.created_at).label("last"),
                func.count(c.purpose).label("with_purpose"))
         .group_by(c.prompt_version).order_by(func.max(c.created_at).desc()))
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(q).mappings()]


def _rows_for(conn, version):
    """call_id -> newest review row for that prompt version."""
    c = classifications.c
    newest = (select(func.max(c.id)).where(c.prompt_version == version).group_by(c.call_id)).scalar_subquery()
    rows = conn.execute(select(classifications).where(c.id.in_(newest))).mappings().all()
    return {r["call_id"]: r for r in rows}


def compare_versions(engine, base, new):
    """Outcomes of the calls reviewed under both versions: a table of base outcome x new outcome,
    and the calls whose outcome changed."""
    with engine.connect() as conn:
        old, cur = _rows_for(conn, base), _rows_for(conn, new)
        started = dict(conn.execute(select(calls.c.call_id, calls.c.started_at)
                                    .where(calls.c.call_id.in_(list(set(old) & set(cur)) or [""]))).all())
    both = sorted(set(old) & set(cur), key=lambda k: started.get(k) or 0, reverse=True)
    labels = list(OUTCOMES) + [NONE]
    ai = lambda r: r["ai_outcome"] or r["outcome"]        # the AI's own answers, before any correction
    table = Counter((ai(old[k]) or NONE, ai(cur[k]) or NONE) for k in both)
    changed = [{"call_id": k, "started_at": started.get(k), "old": ai(old[k]), "new": ai(cur[k]),
                "old_evidence": old[k]["evidence"], "new_evidence": cur[k]["evidence"],
                "purpose": cur[k]["purpose"]}
               for k in both if ai(old[k]) != ai(cur[k])]
    used = [x for x in labels if any(table[(x, y)] or table[(y, x)] for y in labels)]
    return {"n": len(both), "same": len(both) - len(changed), "labels": used,
            "table": {(a, b): table[(a, b)] for a in used for b in used}, "changed": changed}


def purpose_vs_history(engine, version):
    """AI purpose against what the data says about the lead: a rough check that the purposes are credible.

    A Sales Enquiry should mostly be a lead's first conversation; Sales Follow Up, Win Back and Onboarding mostly later ones.
    The data only starts at the first imported call, so a lead pitched before then looks 'first' here.
    """
    with engine.connect() as conn:
        reviews = _rows_for(conn, version)
        convs = conn.execute(select(calls.c.call_id, calls.c.lead_id, calls.c.started_at)
                             .where(calls.c.transcript.isnot(None), is_first_in_conversation())
                             .order_by(calls.c.started_at)).all()
    last_seen, position = {}, {}
    for call_id, lead, started in convs:
        if not lead:
            position[call_id] = HISTORY[0]
        elif lead not in last_seen:
            position[call_id] = HISTORY[1]
        else:
            gap = (started - last_seen[lead]).days if started and last_seen[lead] else 0
            position[call_id] = HISTORY[2] if gap <= 7 else HISTORY[3]
        if lead:
            last_seen[lead] = started
    table = Counter((r["purpose"], position.get(k, HISTORY[0])) for k, r in reviews.items() if r["purpose"])
    rows = [p for p in PURPOSES if any(table[(p, h)] for h in HISTORY)]
    confidence = Counter(r["purpose_confidence"] or NONE for r in reviews.values() if r["purpose"])
    return {"rows": rows, "columns": HISTORY, "table": {(p, h): table[(p, h)] for p in rows for h in HISTORY},
            "total": sum(table.values()), "confidence": dict(confidence),
            "has_leads": any(table[(p, h)] for p in rows for h in HISTORY[1:])}


# The Sale Type each purpose should have: a count outside it is worth opening.
EXPECTED_SALE_TYPE = {"Sales Enquiry": "New Business", "Sales Follow Up": "New Business", "Win Back": "New Business",
                      "Cancellation": "Retention"}


def purpose_vs_sale_type(engine):
    """Each conversation's latest review: purpose x sale type, and sale type x outcome (the Calls page's view)."""
    c = latest(classifications)
    with engine.connect() as conn:
        rows = conn.execute(select(c.c.purpose, c.c.sale_type, c.c.outcome)
                            .select_from(calls.join(c, c.c.call_id == calls.c.call_id))
                            .where(is_first_in_conversation())).all()
    by_purpose = Counter((p or NONE, s or NONE) for p, s, _ in rows)
    by_outcome = Counter((s or NONE, o or NONE) for _, s, o in rows)
    purposes = [p for p in list(PURPOSES) + sorted({p for p, _ in by_purpose} - set(PURPOSES) - {NONE}) + [NONE]
                if any(by_purpose[(p, s)] for s in list(SALE_TYPES) + [NONE])]
    types = [s for s in list(SALE_TYPES) + [NONE] if any(by_purpose[(p, s)] for p in purposes)]
    outcomes = [o for o in list(OUTCOMES) + [NONE] if any(by_outcome[(s, o)] for s in types)]
    unexpected = sum(n for (p, s), n in by_purpose.items() if p in EXPECTED_SALE_TYPE and s != EXPECTED_SALE_TYPE[p])
    return {"total": len(rows), "purposes": purposes, "types": types, "outcomes": outcomes,
            "by_purpose": dict(by_purpose), "by_outcome": dict(by_outcome), "expected": EXPECTED_SALE_TYPE,
            "unexpected": unexpected, "no_sale": NO_SALE}


def committed_without_crm_sale(engine):
    """AI reviews of Committed that the CRM does not back with a sale, checked against the prospect's
    next conversation (sequence.committed_checks). Contradicted ones are corrected to Follow Up (next
    call within FOLLOW_UP_DAYS) or No Commitment (later)."""
    from .sequence import FOLLOW_UP_DAYS, committed_checks
    with engine.connect() as conn:
        found = committed_checks(conn)
    verdicts = Counter()
    for f in found:
        if f["verdict"] == "supported":
            verdicts["Supported: next conversation is On Board"] += 1
        elif f["verdict"] == "contradicted":
            verdicts["Corrected to Follow Up: next sales call within %d days" % FOLLOW_UP_DAYS
                     if f["gap_days"] <= FOLLOW_UP_DAYS else
                     "Corrected to No Commitment: next sales call after %d days" % FOLLOW_UP_DAYS] += 1
        elif f["next_call_id"]:
            verdicts["Cannot tell: next conversation Other or not reviewed"] += 1
        else:
            verdicts["No later conversation"] += 1
    return {"verdicts": dict(verdicts), "total": len(found),
            "contradicted": [f for f in found if f["verdict"] == "contradicted"]}


CRM_ROWS = ("Sold on the call", "Sold after the call", "No sale", "No CRM data")


def crm_vs_ai(engine):
    """Each reviewed conversation's CRM result against its AI outcome (after any correction), leaving
    out On Board conversations. CRM result: sold on the call (HasSale = 1 with SaleAfterCall = 0),
    sold after the call (SaleAfterCall = 1), no sale, or no CRM data (not matched to a lead).
    missed: conversations sold on the call whose AI outcome is not Committed."""
    from sqlalchemy import case
    c = latest(classifications)
    on_call = func.max(case((and_(calls.c.has_sale == 1, calls.c.sale_after_call == 0), 1), else_=0))
    after = func.max(case((calls.c.sale_after_call == 1, 1), else_=0))
    crm = (select(func.coalesce(calls.c.conversation_id, calls.c.call_id).label("conv"), on_call.label("on_call"),
                  after.label("after"), func.count(calls.c.sale_after_call).label("known"))
           .group_by(func.coalesce(calls.c.conversation_id, calls.c.call_id)).subquery())
    with engine.connect() as conn:
        rows = conn.execute(select(calls.c.call_id, calls.c.started_at, c.c.outcome, c.c.evidence, c.c.purpose,
                                   crm.c.on_call, crm.c.after, crm.c.known)
                            .select_from(calls.join(c, c.c.call_id == calls.c.call_id)
                                         .outerjoin(crm, crm.c.conv == calls.c.call_id))
                            .where(is_first_in_conversation(),
                                   or_(c.c.purpose.is_(None), c.c.purpose != "On Board"))).mappings().all()
    table, missed = Counter(), []
    for r in rows:
        status = ("Sold on the call" if r["on_call"] else "Sold after the call" if r["after"]
                  else "No sale" if r["known"] else "No CRM data")
        table[(status, r["outcome"] or NONE)] += 1
        if status == "Sold on the call" and r["outcome"] != "Committed":
            missed.append({"call_id": r["call_id"], "started_at": r["started_at"], "outcome": r["outcome"],
                           "evidence": r["evidence"], "purpose": r["purpose"]})
    columns = [o for o in list(OUTCOMES) + [NONE] if any(table[(s, o)] for s in CRM_ROWS)]
    rows_used = [s for s in CRM_ROWS if any(table[(s, o)] for o in columns)]
    if rows_used == ["No CRM data"]:
        rows_used = []                    # nothing to check against until CRM data is imported
    return {"rows": rows_used, "columns": columns, "table": {(s, o): table[(s, o)] for s in rows_used for o in columns},
            "totals": {s: sum(table[(s, o)] for o in columns) for s in rows_used},
            "missed": sorted(missed, key=lambda m: m["started_at"] or 0, reverse=True)}
