"""Run the two AI steps on each conversation and store the results.

Order per conversation:
  1. Classify the outcome. If it is Not Relevant, stop (saves the second AI call).
  2. Analyse: the AI tags each numbered Salesperson sentence and answers the whole-call questions;
     every count is then worked out in code (tagging.py), plus Echo and Pull not Push.
The classification also records the call's purpose (PURPOSES) and Sale Type (New Business, Upsell,
Retention or None). Only sales conversations (Sale Type not None) get the tool analysis.
Each result row records the prompt version and model, so a changed prompt is re-run
without overwriting earlier results.
"""
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import and_, exists, func, not_, or_, select

from .db import analyses, calls, classifications, conversation_info, errors, is_first_in_conversation
from .fields import parse_analysis, question_coverage
from .llm import LLMClient
from .sequence import ON_BOARD, correct_committed, prior_sale
from .tagging import format_numbered
from .transcript import count_echoes, count_pull_not_push, parse_turns

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
PROMPT_FILES = {"analyse": "analyse_all_sales.txt", "classify": "classify_call.txt"}
# Not Sales: a meaningful conversation with nothing sold (Sale Type None). Left out of Stats like Not Relevant.
OUTCOMES = ("Committed", "Buy In", "Follow Up", "No Commitment", "Not Relevant", "Not Sales")
PURPOSES = ("Sales Enquiry", "Sales Follow Up", "Win Back", "Onboarding", "Client Support", "Payer Support",
            "Payment Check", "Cancellation", "Other")
SALES_PURPOSES = ("Sales Enquiry", "Sales Follow Up", "Win Back")
NO_SALE = "None"
SALE_TYPES = ("New Business", "Upsell", "Retention", NO_SALE)
NO_TOOL_REVIEW = ("Not Relevant", "Not Sales")     # outcomes that get no tool analysis or custom tests
QUALIFIED = ("Yes", "No", "Ignored")    # Ignored = qualification not discussed; only No is left out of Stats


def load_prompts():
    prompts = {}
    for step, name in PROMPT_FILES.items():
        text = (PROMPT_DIR / name).read_text(encoding="utf-8")
        prompts[step] = {"text": text, "version": hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]}
    return prompts


def _pick(value, choices):
    text = str(value or "").strip().strip('"')
    for c in choices:
        if text.lower() == c.lower():
            return c
    return None


def parse_classification(result):
    """The review's answers. Not Sales and Sale Type None always go together: if the AI gives one
    without the other, both are set to no sale (a voicemail stays Not Relevant)."""
    levels = ("High", "Medium", "Low")
    outcome, sale_type = _pick(result.get("Outcome"), OUTCOMES), _pick(result.get("Sale Type"), SALE_TYPES)
    if outcome == "Not Sales":
        sale_type = NO_SALE
    elif sale_type == NO_SALE and outcome not in (None, "Not Relevant"):
        outcome = "Not Sales"
    return {"outcome": outcome, "sale_type": sale_type,
            "evidence": result.get("Evidence"),
            "confidence": _pick(result.get("Confidence"), levels),
            "purpose": _pick(result.get("Purpose"), PURPOSES),
            "purpose_evidence": result.get("Purpose Evidence"),
            "purpose_confidence": _pick(result.get("Purpose Confidence"), levels),
            "qualified": _pick(result.get("Qualified"), QUALIFIED),
            "qualified_evidence": result.get("Qualified Evidence")}


def _done(conn, table, call_id, version, model):
    return conn.execute(select(table.c.id).where(and_(
        table.c.call_id == call_id, table.c.prompt_version == version, table.c.model == model))).first()


def conversation_transcript(engine, call_id):
    """The call's transcript, joined in time order with any later calls merged into its conversation."""
    with engine.connect() as conn:
        parts = conn.execute(select(calls.c.transcript).where(calls.c.conversation_id == call_id)
                             .order_by(calls.c.started_at)).scalars().all()
        if not parts:
            parts = conn.execute(select(calls.c.transcript).where(calls.c.call_id == call_id)).scalars().all()
    return "  ".join(p for p in parts if p)


def process_call(engine, client, prompts, call_id, overwrite=False, review=True, analyse=True):
    """Run whichever steps this conversation still needs. Results are stored on its first call.

    review: run the AI review (classification) first; without it the analysis runs straight away.
    analyse: run the analysis; review=True, analyse=False runs the review only and leaves any
    stored analysis alone.
    With overwrite, every step that runs replaces all earlier results of that step for the call.
    Without it, results are kept per prompt version: a new prompt adds a row and leaves the old one,
    so old and new can be compared.
    A conversation after a CRM sale on its lead is On Board (sequence.py): it gets a review row with
    purpose On Board and no outcome, without calling the AI, and no tool analysis.
    Returns the outcome label ("Analysed" when the review is skipped, "On Board" for those), or None on failure.
    """
    with engine.connect() as conn:
        reason = prior_sale(conn, call_id)
    if reason:
        if review:
            version, model = prompts["classify"]["version"], client.model
            with engine.begin() as conn:
                if overwrite:
                    conn.execute(classifications.delete().where(classifications.c.call_id == call_id))
                if overwrite or not _done(conn, classifications, call_id, version, model):
                    conn.execute(classifications.insert().values(
                        call_id=call_id, prompt_version=version, model=model, purpose=ON_BOARD,
                        purpose_evidence=reason, purpose_confidence="High", raw_json=json.dumps({"rule": reason})))
        return ON_BOARD
    turns = parse_turns(conversation_transcript(engine, call_id))
    text = format_numbered(turns)          # Salesperson sentences numbered [S1], [S2], ...
    model = client.model
    if not turns:
        _log_error(engine, call_id, "transcript", "No speaker turns found in transcript")
        return None

    def check(step, result):
        """Record an error (the result is still kept) when the AI skipped listed questions."""
        if step == "analyse":
            done, listed = question_coverage(result, turns)
            if listed and done < listed:
                _log_error(engine, call_id, "analyse", f"AI classified {done} of {listed} listed questions")

    def run(step, table, parser, extra=None):
        p = prompts[step]
        with engine.connect() as conn:
            if not overwrite and _done(conn, table, call_id, p["version"], model):
                row = conn.execute(select(table).where(and_(
                    table.c.call_id == call_id, table.c.prompt_version == p["version"],
                    table.c.model == model))).mappings().first()
                return dict(row)
        result = client.complete_json(p["text"], text)
        check(step, result)
        row = {"call_id": call_id, "prompt_version": p["version"], "model": model,
               "temperature": getattr(client, "temperature", None),
               "raw_json": json.dumps(result), **parser(result), **(extra or {})}
        with engine.begin() as conn:
            if overwrite:
                conn.execute(table.delete().where(table.c.call_id == call_id))
            conn.execute(table.insert().values(**row))
        return row

    if not review:
        outcome = "Analysed"
    else:
        try:
            outcome = run("classify", classifications, parse_classification)["outcome"]
        except Exception as e:
            _log_error(engine, call_id, "classify", str(e))
            return None
    if not analyse:
        return outcome
    if outcome in NO_TOOL_REVIEW:
        if overwrite:  # an earlier analysis no longer applies
            with engine.begin() as conn:
                conn.execute(analyses.delete().where(analyses.c.call_id == call_id))
        return outcome

    questions, statements = count_pull_not_push(turns)
    code_counts = {"echo_count": count_echoes(turns), "pull_questions": questions, "push_statements": statements}
    try:
        run("analyse", analyses, lambda r: parse_analysis(r, turns), code_counts)
    except Exception as e:
        _log_error(engine, call_id, "analyse", str(e))
        if not review:
            return None
    return outcome


def _log_error(engine, call_id, step, message):
    with engine.begin() as conn:
        conn.execute(errors.insert().values(call_id=call_id, step=step, message=message[:2000]))


def pending_call_ids(engine, prompts, model, min_duration=0, limit=None, start=None, end=None, overwrite=False,
                     review=True, analyse=True):
    """Calls that still need any step for the current prompt versions and model (all of them with overwrite).

    Without review only the analysis counts; calls an earlier review found Not Relevant are still skipped.
    Review only (analyse=False): only the review counts.
    """
    def has(table, version):
        return exists().where(and_(table.c.call_id == calls.c.call_id,
                                   table.c.prompt_version == version, table.c.model == model))

    # no tool analysis for Not Relevant, Not Sales or On Board conversations
    not_relevant = exists().where(and_(classifications.c.call_id == calls.c.call_id,
                                       classifications.c.prompt_version == prompts["classify"]["version"],
                                       classifications.c.model == model,
                                       or_(classifications.c.outcome.in_(NO_TOOL_REVIEW),
                                           classifications.c.purpose == ON_BOARD)))
    needs = or_(not_(has(classifications, prompts["classify"]["version"])),
                and_(not_(not_relevant), not_(has(analyses, prompts["analyse"]["version"]))))
    if not review:
        needs = and_(not_(not_relevant), not_(has(analyses, prompts["analyse"]["version"])))
    elif not analyse:
        needs = not_(has(classifications, prompts["classify"]["version"]))
    conv = conversation_info()
    q = (select(calls.c.call_id).outerjoin(conv, conv.c.conv_id == calls.c.call_id)
         .where(calls.c.transcript.isnot(None), is_first_in_conversation()))
    if not overwrite:
        q = q.where(needs)
    elif not review:
        q = q.where(not_(not_relevant))
    if min_duration:  # the whole conversation's length, not just its first call
        q = q.where(func.coalesce(conv.c.conv_duration_s, calls.c.duration_s) >= min_duration)
    if start:
        q = q.where(calls.c.started_at >= start)
    if end:
        q = q.where(calls.c.started_at < end)
    q = q.order_by(calls.c.started_at.desc())
    if limit:
        q = q.limit(limit)
    with engine.connect() as conn:
        return list(conn.execute(q).scalars())


# (review, analyse) -> what the progress message calls it
STEP_NAMES = {(False, True): "analysis only", (True, True): "AI review, then analysis", (True, False): "AI review only"}
# The Analyse page's step choice -> (review, analyse)
STEPS = {"analyse": (False, True), "both": (True, True), "review": (True, False)}


class Runner:
    """Processes pending calls in a background thread, a few at a time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._stop = threading.Event()
        self.state = {"running": False, "total": 0, "done": 0, "failed": 0, "not_relevant": 0, "on_board": 0,
                      "started_at": None, "finished_at": None, "message": ""}

    def status(self):
        with self._lock:
            return dict(self.state)

    def stop(self):
        self._stop.set()

    def start(self, engine, client=None, limit=None, min_duration=0, start=None, end=None, workers=None,
              overwrite=False, review=False, temperature=None, analyse=True):
        with self._lock:
            if self.state["running"]:
                return False, "Analysis is already running."
        if not (review or analyse):
            return False, "Choose at least one step to run."
        client = client or LLMClient()
        if not client.ready():
            return False, "OPENAI_API_KEY is not set, so the analysis cannot run."
        if temperature is not None:
            client.temperature = temperature
        temp = getattr(client, "temperature", None)
        prompts = load_prompts()
        ids = pending_call_ids(engine, prompts, client.model, min_duration, limit, start, end, overwrite, review,
                               analyse)
        name = STEP_NAMES[(review, analyse)]
        if not ids:
            return False, "No calls need analysing."
        workers = workers or int(os.environ.get("ANALYSIS_WORKERS", "4"))
        self._stop.clear()
        with self._lock:
            self.state.update(running=True, total=len(ids), done=0, failed=0, not_relevant=0, on_board=0,
                              started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              finished_at=None, message=f"{'Re-running (overwrite)' if overwrite else 'Running'} {len(ids)} calls with "
                                      f"{client.model} at temperature {'default' if temp is None else f'{temp:g}'}: "
                                      f"{name}")
        self._thread = threading.Thread(target=self._run, args=(engine, client, prompts, ids, workers, overwrite, review, analyse),
                                        daemon=True)
        self._thread.start()
        return True, f"Started {name} on {len(ids)} calls."

    def _run(self, engine, client, prompts, ids, workers, overwrite=False, review=False, analyse=True):
        def one(call_id):
            if self._stop.is_set():
                return
            outcome = process_call(engine, client, prompts, call_id, overwrite, review, analyse)
            with self._lock:
                self.state["done"] += 1
                if outcome is None:
                    self.state["failed"] += 1
                elif outcome == "Not Relevant":
                    self.state["not_relevant"] += 1
                elif outcome == ON_BOARD:
                    self.state["on_board"] += 1
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                list(pool.map(one, ids))
            message = "Stopped." if self._stop.is_set() else "Finished."
            if review:                          # later calls can now confirm or contradict AI sales
                with engine.begin() as conn:
                    fixed = correct_committed(conn)
                message += f" {fixed} AI Committed reviews corrected by the next call." if fixed else ""
        except Exception as e:  # keep the runner usable after an unexpected error
            message = f"Stopped by an error: {e}"
        with self._lock:
            self.state.update(running=False, message=message,
                              finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


runner = Runner()
