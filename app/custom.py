"""Custom tests: a question written in the app, run over the conversations, used in Stats.

Three kinds:
  - choice: the AI picks one answer from a list, e.g. the Prospect's Because (Relationship,
    Reputation, Revenge, Not found). Stats can break success down by answer, or keep one answer.
  - count: the AI counts something, e.g. how often the Salesperson asked how important it is.
    Stats treats it like any other tool.
  - phrase: no AI. Counts the Salesperson's sentences containing any of the phrases, optionally only
    those the tool analysis gave one question type (e.g. importance). Also a tool in Stats.

Answers are kept per version (a hash of the test's wording), so editing a test starts a fresh set and
Stats only uses answers to the current wording.
"""
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from sqlalchemy import and_, exists, func, not_, or_, select

from .db import (analyses, calls, classifications, conversation_info, custom_answers, custom_tests,
                 is_first_in_conversation, latest)
from .fields import QUESTIONS_KEY, Field
from .sequence import ON_BOARD
from .tagging import TYPES, _numbered
from .transcript import parse_turns

KINDS = {"choice": "AI picks one answer", "count": "AI counts", "phrase": "Phrase count (no AI)"}
QTYPES = [t for t in TYPES if t != "not_question"]
PHRASE_MODEL = "phrase"
UNCLEAR = "(unclear)"

PROMPT = """You are reviewing the transcript of a sales conversation between a Marshall Freeman Salesperson and a \
Prospect who may want debt collection services. Each line starts with "Salesperson:" or "Prospect:".

Question: {question}

{answer}

Respond only with a valid JSON object in this format, starting with {{ and ending with }}, with no other text:
{{"Answer": {shape}, "Evidence": "the words from the transcript that show it, as a short quote; an empty string if there are none"}}"""


def column(test):
    return f"custom_{test['id']}"


def options(test):
    return [o.strip() for o in (test.get("options") or "").splitlines() if o.strip()]


def phrases(test):
    return [p.strip() for p in (test.get("question") or "").splitlines() if p.strip()]


def version(test):
    key = json.dumps([test["kind"], (test.get("question") or "").strip(), options(test), test.get("qtype") or ""])
    return hashlib.sha1(key.encode()).hexdigest()[:12]


def build_prompt(test):
    if test["kind"] == "choice":
        answer = "Answer with exactly one of: " + ", ".join(f'"{o}"' for o in options(test)) + "."
        shape = " or ".join(f'"{o}"' for o in options(test))
    else:
        answer = "Answer with a whole number: how many times it happened (0 if it never did)."
        shape = "a number"
    return PROMPT.format(question=(test.get("question") or "").strip(), answer=answer, shape=shape)


def parse_answer(test, result):
    """The AI's reply -> (answer, count, evidence)."""
    result = result if isinstance(result, dict) else {}
    raw, evidence = result.get("Answer"), str(result.get("Evidence") or "")[:2000]
    if test["kind"] == "choice":
        text = str(raw or "").strip().lower()
        match = next((o for o in options(test) if o.lower() == text), None)
        return (match or UNCLEAR), None, evidence
    try:
        count = max(0, int(float(raw)))
    except (TypeError, ValueError):
        count = None
    return None, count, evidence


def _norm(text):
    return " " + re.sub(r"[^a-z0-9']+", " ", text.lower().replace("’", "'")).strip() + " "


def phrase_count(test, turns, tags=None):
    """Salesperson sentences containing any of the phrases (whole words, ignoring case and punctuation).
    With a question type set, only sentences the tool analysis gave that type (tags: {number: type}).
    Returns (count, up to three matching sentences)."""
    wanted = [_norm(p) for p in phrases(test) if _norm(p).strip()]
    qtype = test.get("qtype") or ""
    found = []
    for n, _, full in _numbered(turns):
        if not n or not any(w in _norm(full) for w in wanted):
            continue
        if qtype and (tags or {}).get(n) != qtype:
            continue
        found.append(full)
    return len(found), " | ".join(found[:3])


def _tags(conn, call_id):
    """{sentence number: type} from the conversation's latest tool analysis."""
    raw = conn.execute(select(analyses.c.raw_json).where(analyses.c.call_id == call_id)
                       .order_by(analyses.c.id.desc()).limit(1)).scalar()
    try:
        answers = json.loads(raw or "{}").get(QUESTIONS_KEY) or {}
    except (ValueError, AttributeError):
        return {}
    out = {}
    for key, value in answers.items():
        m = re.fullmatch(r"\s*\[?S?(\d+)\]?\s*", str(key), re.I)
        if isinstance(value, (list, tuple)):
            kind = value[0] if value else None
        elif isinstance(value, dict):
            kind = value.get("type")
        else:
            kind = str(value).partition("/")[0]
        if m and kind:
            out[int(m.group(1))] = str(kind).strip().lower().replace(" ", "_")
    return out


def get_test(engine, test_id):
    with engine.connect() as conn:
        row = conn.execute(select(custom_tests).where(custom_tests.c.id == test_id)).mappings().first()
    return dict(row) if row else None


def all_tests(engine):
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(select(custom_tests).order_by(custom_tests.c.id)).mappings()]


def check_test(form):
    """Clean a test from the form. Returns (test, problem)."""
    test = {"name": (form.get("name") or "").strip()[:120], "kind": form.get("kind"),
            "question": (form.get("question") or "").strip(), "options": (form.get("options") or "").strip(),
            "qtype": form.get("qtype") if form.get("qtype") in QTYPES else None}
    if not test["name"]:
        return test, "Give the test a name."
    if test["kind"] not in KINDS:
        return test, "Choose what kind of test it is."
    if not test["question"]:
        return test, "Write the phrases to look for." if test["kind"] == "phrase" else "Write the question for the AI."
    if test["kind"] == "choice" and len(options(test)) < 2:
        return test, "List at least two answers, one per line."
    if test["kind"] != "choice":
        test["options"] = ""
    if test["kind"] != "phrase":
        test["qtype"] = None
    return test, None


def target_ids(engine, test, model, purposes=None, min_duration=0, start=None, end=None, limit=None,
               overwrite=False):
    """Reviewed sales conversations (not On Board, Not Relevant or Not Sales) still needing this test's current
    version (every one with overwrite). With a limit, a random sample of that many (a theory test looks
    across all dates); without one, all of them, newest first."""
    c = latest(classifications)
    conv = conversation_info()
    q = (select(calls.c.call_id).select_from(calls.join(c, c.c.call_id == calls.c.call_id)
                                             .outerjoin(conv, conv.c.conv_id == calls.c.call_id))
         .where(calls.c.transcript.isnot(None), is_first_in_conversation(),
                or_(c.c.purpose.is_(None), c.c.purpose != ON_BOARD),
                or_(c.c.outcome.is_(None), c.c.outcome.notin_(("Not Relevant", "Not Sales")))))
    if purposes:
        q = q.where(c.c.purpose.in_(tuple(purposes)))
    if min_duration:
        q = q.where(func.coalesce(conv.c.conv_duration_s, calls.c.duration_s) >= min_duration)
    if start:
        q = q.where(calls.c.started_at >= start)
    if end:
        q = q.where(calls.c.started_at < end)
    if not overwrite:
        q = q.where(not_(exists().where(and_(custom_answers.c.call_id == calls.c.call_id,
                                             custom_answers.c.test_id == test["id"],
                                             custom_answers.c.version == version(test),
                                             custom_answers.c.model == model))))
    q = q.order_by(func.random()).limit(limit) if limit else q.order_by(calls.c.started_at.desc())
    with engine.connect() as conn:
        return list(conn.execute(q).scalars())


def run_one(engine, client, test, call_id, overwrite=False):
    """Answer the test for one conversation and store it. Returns True on success."""
    from .analysis import _log_error, conversation_transcript
    turns = parse_turns(conversation_transcript(engine, call_id))
    if not turns:
        return False
    try:
        if test["kind"] == "phrase":
            with engine.connect() as conn:
                tags = _tags(conn, call_id) if test.get("qtype") else None
            answer, (count, evidence), model = None, phrase_count(test, turns, tags), PHRASE_MODEL
        else:
            text = "\n".join(f"{speaker}: {said}" for speaker, said in turns)
            answer, count, evidence = parse_answer(test, client.complete_json(build_prompt(test), text))
            model = client.model
    except Exception as e:
        _log_error(engine, call_id, f"custom {test['id']}", str(e))
        return False
    with engine.begin() as conn:
        if overwrite:
            conn.execute(custom_answers.delete().where(and_(custom_answers.c.call_id == call_id,
                                                            custom_answers.c.test_id == test["id"])))
        conn.execute(custom_answers.insert().values(test_id=test["id"], call_id=call_id, version=version(test),
                                                    model=model, answer=answer, count=count, evidence=evidence))
    return True


def current_answers(conn, test):
    """call_id -> newest answer row to the test's current wording."""
    a = custom_answers.c
    newest = (select(func.max(a.id)).where(a.test_id == test["id"], a.version == version(test))
              .group_by(a.call_id)).scalar_subquery()
    return {r["call_id"]: r for r in conn.execute(select(custom_answers).where(a.id.in_(newest))).mappings()}


def summary(engine, test, recent=30):
    """How the answers to the current wording are spread, and the newest answers with their evidence."""
    with engine.connect() as conn:
        rows = current_answers(conn, test)
        started = dict(conn.execute(select(calls.c.call_id, calls.c.started_at)
                                    .where(calls.c.call_id.in_(list(rows) or [""]))).all())
    if test["kind"] == "choice":
        spread = {}
        for r in rows.values():
            spread[r["answer"]] = spread.get(r["answer"], 0) + 1
        order = options(test) + [UNCLEAR]
        spread = [(k, spread[k]) for k in order if k in spread]
    else:
        counts = [r["count"] for r in rows.values() if r["count"] is not None]
        spread = [("Conversations", len(counts)), ("Used at least once", sum(1 for x in counts if x > 0)),
                  ("Total uses", sum(counts))]
    newest = sorted(rows.values(), key=lambda r: started.get(r["call_id"]) or datetime.min, reverse=True)
    return {"n": len(rows), "spread": spread,
            "recent": [dict(r, started_at=started.get(r["call_id"])) for r in newest[:recent]],
            "all": [dict(r, started_at=started.get(r["call_id"])) for r in newest]}


def stats_columns(engine):
    """For Stats: ({column: {call_id: value}}, count tests as tool Fields, choice tests)."""
    values, tools, choices = {}, [], []
    with engine.connect() as conn:
        for test in all_tests(engine):
            rows = current_answers(conn, test)
            if not rows:
                continue
            if test["kind"] == "choice":
                values[column(test)] = {k: r["answer"] for k, r in rows.items() if r["answer"] != UNCLEAR}
                choices.append(dict(test, column=column(test), answers=options(test)))
            else:
                values[column(test)] = {k: r["count"] for k, r in rows.items() if r["count"] is not None}
                tools.append(Field(column(test), f"{test['name']} (custom)", "count"))
    return values, tools, choices


class CustomRunner:
    """Runs one custom test over the conversations in a background thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.state = {"running": False, "total": 0, "done": 0, "failed": 0, "message": "", "test_id": None}

    def status(self):
        with self._lock:
            return dict(self.state)

    def stop(self):
        self._stop.set()

    def start(self, engine, test, client=None, overwrite=False, workers=4, **filters):
        from .llm import LLMClient
        with self._lock:
            if self.state["running"]:
                return False, "A custom test is already running."
        ai = test["kind"] != "phrase"
        client = client or LLMClient()
        if ai and not client.ready():
            return False, "OPENAI_API_KEY is not set, so the test cannot run."
        model = client.model if ai else PHRASE_MODEL
        ids = target_ids(engine, test, model, overwrite=overwrite, **filters)
        if not ids:
            return False, "No conversations need this test."
        self._stop.clear()
        with self._lock:
            self.state.update(running=True, total=len(ids), done=0, failed=0, test_id=test["id"],
                              message=f"Running \"{test['name']}\" on {len(ids)} conversations"
                                      + (f" with {client.model}" if ai else ""))
        threading.Thread(target=self._run, args=(engine, client, test, ids, overwrite, workers if ai else 1),
                         daemon=True).start()
        return True, f"Started \"{test['name']}\" on {len(ids)} conversations."

    def _run(self, engine, client, test, ids, overwrite, workers):
        def one(call_id):
            if self._stop.is_set():
                return
            ok = run_one(engine, client, test, call_id, overwrite)
            with self._lock:
                self.state["done"] += 1
                self.state["failed"] += 0 if ok else 1
        try:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                list(pool.map(one, ids))
            message = "Stopped." if self._stop.is_set() else "Finished."
        except Exception as e:
            message = f"Stopped by an error: {e}"
        with self._lock:
            self.state.update(running=False, message=f"\"{test['name']}\": {message}",
                              finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))


runner = CustomRunner()
