import csv
import io
import zipfile
from datetime import datetime, timedelta, timezone

from flask import (Blueprint, Response, abort, current_app, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)
from sqlalchemy import and_, func, or_, select
from werkzeug.datastructures import MultiDict

from . import custom as ct
from . import stats as st
from .analysis import NO_SALE, OUTCOMES, PURPOSES, SALE_TYPES, STEPS, conversation_transcript, load_prompts, runner
from .auth import (attempt_login, client_ip, hash_password, locked_out, login_required,
                   password_problem)
from .db import (analyses, calls, classifications, conversation_info, custom_answers, custom_tests, errors,
                 is_first_in_conversation, latest, users)
from .fields import ALL_FIELDS, FIELDS_BY_COLUMN
from .importer import ImportErrorWithReason, import_csv, read_text
from .llm import LLMClient
from .localtime import local_midnight_utc, to_local
from .review_check import (committed_without_crm_sale, compare_versions, crm_vs_ai, purpose_vs_history, purpose_vs_sale_type,
                           review_versions)
from .transcript import parse_turns

bp = Blueprint("main", __name__)


def engine():
    return current_app.engine


def parse_date(value, end=False):
    """Local 'YYYY-MM-DD' to the stored (UTC) time it starts at. An end date is inclusive,
    so it returns the start of the next local day."""
    if not value:
        return None
    try:
        d = datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None
    return local_midnight_utc(d + timedelta(days=1) if end else d)


def int_arg(source, name, default=0):
    try:
        return max(0, int(source.get(name) or default))
    except ValueError:
        return default


# ---------------------------------------------------------------- login

@bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        ip = client_ip()
        if locked_out(engine(), ip):
            error = "Too many failed attempts. Try again in 15 minutes."
        else:
            user = attempt_login(engine(), request.form.get("email"), request.form.get("password"), ip)
            if user:
                session.clear()
                session["user_id"] = user["id"]
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("main.home"))
            error = "Email or password is incorrect."
    with engine().connect() as conn:
        no_users = not conn.execute(select(func.count()).select_from(users)).scalar()
    return render_template("login.html", error=error, no_users=no_users)


@bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("main.login"))


# ---------------------------------------------------------------- import (on Calls) and analysis

def counts():
    c = latest(classifications)
    with engine().connect() as conn:
        by_purpose = dict(conn.execute(select(c.c.purpose, func.count()).group_by(c.c.purpose)).all())
        by_sale_type = dict(conn.execute(select(c.c.sale_type, func.count()).group_by(c.c.sale_type)).all())
        total = conn.execute(select(func.count()).select_from(calls)).scalar()
        analysed = conn.execute(select(func.count(func.distinct(analyses.c.call_id)))).scalar()
        by_outcome = dict(conn.execute(select(c.c.outcome, func.count()).group_by(c.c.outcome)).all())
        reviewed = conn.execute(select(func.count()).select_from(c)).scalar()
        crm_sold = conn.execute(
            select(func.count(func.distinct(func.coalesce(calls.c.conversation_id, calls.c.call_id))))
            .where(or_(calls.c.sale_after_call == 1, and_(calls.c.has_sale == 1, calls.c.sale_after_call == 0)))
        ).scalar()
        leads = conn.execute(select(func.count(func.distinct(calls.c.lead_id)))).scalar()
        first, last = conn.execute(select(func.min(calls.c.started_at), func.max(calls.c.started_at))).first()
    return {"total": total, "analysed": analysed, "reviewed": reviewed, "crm_sold": crm_sold,
            "by_outcome": by_outcome, "by_purpose": by_purpose, "by_sale_type": by_sale_type, "leads": leads,
            "first": first, "last": last}


@bp.route("/")
@login_required
def home():
    return redirect(url_for("main.calls_report"))


@bp.route("/analyse")
@login_required
def analyse_page():
    with engine().connect() as conn:
        recent_errors = conn.execute(select(errors).order_by(errors.c.id.desc()).limit(10)).mappings().all()
    client = LLMClient()
    prompts = load_prompts()
    versions = review_versions(engine())
    base, new = review_pair(request.args, versions, prompts)
    check = compare_versions(engine(), base, new) if base and new and base != new else None
    history = purpose_vs_history(engine(), new) if new else None
    return render_template("analyse.html", counts=counts(), status=runner.status(), errors=recent_errors,
                           api_ready=client.ready(), model=client.model, prompts=prompts,
                           temperature=client.temperature, versions=versions, base=base, new=new,
                           check=check, history=history, committed=committed_without_crm_sale(engine()),
                           crm=crm_vs_ai(engine()), sale_check=purpose_vs_sale_type(engine()))


def review_pair(args, versions, prompts):
    """The two AI review versions to compare: chosen, or else the current prompt against the one before."""
    known = [v["prompt_version"] for v in versions]
    current = prompts["classify"]["version"]
    new = args.get("new") if args.get("new") in known else (current if current in known else (known or [None])[0])
    others = [v for v in known if v != new]
    base = args.get("base") if args.get("base") in others else (others or [None])[0]
    return base, new


@bp.route("/analyse/missed-sales.csv")
@login_required
def missed_sales_export():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "started_at_local", "ai_outcome", "ai_evidence", "purpose"])
    for r in crm_vs_ai(engine())["missed"]:
        w.writerow([r["call_id"], to_local(r["started_at"]).strftime("%Y-%m-%d %H:%M:%S") if r["started_at"] else "",
                    r["outcome"] or "", r["evidence"] or "", r["purpose"] or ""])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=missed_sales.csv"})


@bp.route("/analyse/committed-contradicted.csv")
@login_required
def committed_contradicted_export():
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "started_at_local", "committed_evidence", "next_call_id", "next_started_at_local",
                "next_purpose", "next_purpose_evidence"])
    fmt = lambda t: to_local(t).strftime("%Y-%m-%d %H:%M:%S") if t else ""
    for r in committed_without_crm_sale(engine())["contradicted"]:
        w.writerow([r["call_id"], fmt(r["started_at"]), r["evidence"] or "", r["next_call_id"],
                    fmt(r["next_started_at"]), r["next_purpose"], r["next_evidence"] or ""])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=committed_contradicted.csv"})


@bp.route("/analyse/review-changes.csv")
@login_required
def review_changes_export():
    versions = review_versions(engine())
    base, new = review_pair(request.args, versions, load_prompts())
    check = compare_versions(engine(), base, new) if base and new and base != new else {"changed": []}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["call_id", "started_at_local", f"outcome_{base}", f"outcome_{new}", f"evidence_{base}",
                f"evidence_{new}", "purpose"])
    for r in check["changed"]:
        w.writerow([r["call_id"], to_local(r["started_at"]).strftime("%Y-%m-%d %H:%M:%S") if r["started_at"] else "",
                    r["old"] or "", r["new"] or "", r["old_evidence"] or "", r["new_evidence"] or "", r["purpose"] or ""])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=review_changes_{base}_{new}.csv"})


@bp.route("/import", methods=["POST"])
@login_required
def import_file():
    upload = request.files.get("file")
    if not upload or not upload.filename:
        flash("Choose a CSV or zip file to import.", "error")
        return redirect(url_for("main.calls_report"))
    try:
        text = read_text(upload.read(), upload.filename)
        result = import_csv(engine(), text, upload.filename)
    except (ImportErrorWithReason, ValueError) as e:
        flash(f"Import failed: {e}", "error")
        return redirect(url_for("main.calls_report"))
    flash(f"Imported {upload.filename}: {result['inserted']} new calls, {result['updated']} updated, "
          f"{result['skipped']} rows skipped. {result['merged']} calls are joined onto an earlier call "
          f"the same day (same lead, or same number where a lead ID is missing).", "ok")
    for problem in result["problems"][:5]:
        flash(problem, "error")
    return redirect(url_for("main.calls_report"))


# button -> (steps, overwrite)
ACTIONS = {"success_review": ("review", False), "tool_update": ("analyse", False), "tool_overwrite": ("analyse", True)}


@bp.route("/analysis/start", methods=["POST"])
@login_required
def analysis_start():
    # The three buttons: AI success review, AI tool review (update), AI tool review (overwrite).
    action = request.form.get("action")
    if action in ACTIONS:
        steps, overwrite = ACTIONS[action]
    else:                          # older form: a Steps choice and an Overwrite tick box
        steps, overwrite = request.form.get("steps"), request.form.get("overwrite") == "1"
    review, analyse = STEPS.get(steps, STEPS["analyse"])
    ok, message = runner.start(engine(), limit=int_arg(request.form, "limit") or None,
                               min_duration=int_arg(request.form, "min_duration"),
                               start=parse_date(request.form.get("start")),
                               end=parse_date(request.form.get("end"), end=True),
                               overwrite=overwrite, review=review, analyse=analyse)
    flash(message, "ok" if ok else "error")
    return redirect(url_for("main.analyse_page"))


@bp.route("/analysis/stop", methods=["POST"])
@login_required
def analysis_stop():
    runner.stop()
    flash("Stopping after the calls in progress finish.", "ok")
    return redirect(url_for("main.analyse_page"))


@bp.route("/api/progress")
@login_required
def api_progress():
    return jsonify(runner.status())


# ---------------------------------------------------------------- reports

REPORT_FIELDS = ALL_FIELDS


def report_query(args):
    """One row per conversation (calls on the same lead within the merge gap are joined)."""
    a, c = latest(analyses), latest(classifications)
    conv = conversation_info()
    duration = func.coalesce(conv.c.conv_duration_s, calls.c.duration_s)
    q = (select(calls.c.call_id, calls.c.started_at, calls.c.salesperson, calls.c.direction,
                duration.label("duration_s"), func.coalesce(conv.c.conv_calls, 1).label("conv_calls"),
                calls.c.lead_id,
                c.c.outcome, c.c.confidence, c.c.purpose, c.c.purpose_confidence, c.c.sale_type, c.c.qualified,
                *[a.c[f.column] for f in REPORT_FIELDS])
         .select_from(calls.outerjoin(a, a.c.call_id == calls.c.call_id)
                      .outerjoin(c, c.c.call_id == calls.c.call_id)
                      .outerjoin(conv, conv.c.conv_id == calls.c.call_id))
         .where(is_first_in_conversation()))
    if (d := parse_date(args.get("start"))):
        q = q.where(calls.c.started_at >= d)
    if (d := parse_date(args.get("end"), end=True)):
        q = q.where(calls.c.started_at < d)
    if args.get("direction"):
        q = q.where(calls.c.direction == args["direction"])
    if args.get("outcome") == "none":
        q = q.where(c.c.call_id.is_(None))
    elif args.get("outcome"):
        q = q.where(c.c.outcome == args["outcome"])
    if args.get("qualified") in ("Yes", "No", "Ignored"):
        q = q.where(c.c.qualified == args["qualified"])
    if args.get("purpose") == "none":
        q = q.where(c.c.purpose.is_(None))
    elif args.get("purpose"):
        q = q.where(c.c.purpose == args["purpose"])
    if args.get("sale_type") in SALE_TYPES:
        q = q.where(c.c.sale_type == args["sale_type"])
    if (m := int_arg(args, "min_duration")):
        q = q.where(duration >= m)
    return q.order_by(calls.c.started_at.desc())


@bp.route("/calls")
@login_required
def calls_report():
    page = max(1, int_arg(request.args, "page", 1))
    q = report_query(request.args)
    with engine().connect() as conn:
        total = conn.execute(select(func.count()).select_from(q.subquery())).scalar()
        rows = conn.execute(q.limit(100).offset((page - 1) * 100)).mappings().all()
    return render_template("calls.html", rows=rows, fields=REPORT_FIELDS, total=total, page=page, counts=counts(),
                           purposes=PURPOSES, outcomes=OUTCOMES, sale_types=SALE_TYPES,
                           pages=max(1, (total + 99) // 100), args=request.args)


@bp.route("/calls/export.csv")
@login_required
def calls_export():
    with engine().connect() as conn:
        rows = conn.execute(report_query(request.args)).mappings().all()
    base = ["call_id", "started_at", "salesperson", "direction", "duration_s", "conv_calls", "lead_id",
            "outcome", "confidence", "purpose", "purpose_confidence", "sale_type", "qualified"]
    count_fields = [f for f in REPORT_FIELDS if f.kind == "count"]
    headers = base + [f.column for f in REPORT_FIELDS]
    labels = (["started_at_local" if h == "started_at" else h for h in base] + [f.label for f in REPORT_FIELDS]
              + [f"{f.label} per 10 min" for f in count_fields] + ["Question share %"])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(labels)
    for r in rows:
        ten = (r["duration_s"] or 0) / 600.0
        per10 = ["" if r[f.column] is None or not ten else round(r[f.column] / ten, 2) for f in count_fields]
        q, s = r["pull_questions"], r["push_statements"]
        share = round(100.0 * q / (q + s), 1) if q is not None and s is not None and (q + s) else ""
        w.writerow([to_local(r[h]).strftime("%Y-%m-%d %H:%M:%S") if h == "started_at" and r[h]
                    else "" if r[h] is None else r[h] for h in headers] + per10 + [share])
    name = f"sales_calls_{datetime.now():%Y%m%d_%H%M}.csv"
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@bp.route("/calls/<call_id>")
@login_required
def call_detail(call_id):
    with engine().connect() as conn:
        call = conn.execute(select(calls).where(calls.c.call_id == call_id)).mappings().first()
        if not call:
            abort(404)
        if call["conversation_id"] and call["conversation_id"] != call_id:
            return redirect(url_for("main.call_detail", call_id=call["conversation_id"]))
        parts = conn.execute(select(calls.c.started_at, calls.c.duration_s)
                             .where(calls.c.conversation_id == call_id)
                             .order_by(calls.c.started_at)).mappings().all()

        def newest(t):
            return conn.execute(select(t).where(t.c.call_id == call_id).order_by(t.c.id.desc())).mappings().first()
        analysis, classification = newest(analyses), newest(classifications)
        call_errors = conn.execute(select(errors).where(errors.c.call_id == call_id)
                                   .order_by(errors.c.id.desc())).mappings().all()
    turns = parse_turns(conversation_transcript(engine(), call_id))
    tagged, names = tagged_sentences(analysis, turns)
    return render_template("call.html", call=call, turns=turns, parts=parts, analysis=analysis,
                           classification=classification, fields=ALL_FIELDS, errors=call_errors,
                           tagged=tagged, names=names)


def tagged_sentences(analysis, turns):
    """What the AI said about each listed question and mirror: [(number, sentence, answer)], plus the names."""
    import json
    from .fields import MIRRORS_KEY, NAMES_KEY, QUESTIONS_KEY
    from .tagging import candidate_questions, parse_mirrors, parse_questions, salesperson_sentences
    try:
        raw = json.loads(analysis["raw_json"]) if analysis and analysis["raw_json"] else {}
    except (TypeError, ValueError):
        raw = {}
    if QUESTIONS_KEY not in raw:
        return None, None
    from .analysis import load_prompts
    if analysis["prompt_version"] != load_prompts()["analyse"]["version"]:
        return "old", None      # numbered under an earlier prompt: the numbers would not line up
    sentences = salesperson_sentences(turns)
    listed = candidate_questions(sentences)
    answers = parse_questions(raw.get(QUESTIONS_KEY), listed)
    mirrors = parse_mirrors(raw.get(MIRRORS_KEY), len(sentences))
    rows = {}
    for n in listed:
        kind, direction = answers.get(n, ("not answered", ""))
        rows[n] = kind.replace("_", " ") + (f", {direction}" if direction and direction != "neither" else "")
    for n, kind in mirrors.items():
        rows[n] = (rows[n] + "; " if n in rows else "") + f"{kind} mirror"
    names = raw.get(NAMES_KEY) or []
    return [(n, sentences[n], rows[n]) for n in sorted(rows)], names if isinstance(names, list) else [names]


# ---------------------------------------------------------------- stats

DEFAULT_SUCCESS = ["Committed"]
DEFAULT_COMPARE = ["Buy In", "Follow Up", "No Commitment"]


SALE_LABEL = "Sale on or after call vs no sale (CRM)"


def _crm_available():
    from .sequence import has_crm_data
    with engine().connect() as conn:
        return has_crm_data(conn)


def success_source(args):
    # The AI review by default: PA's call export has no CRM sale data. The CRM record stays as an
    # option for when sale data is joined in later.
    return "sale" if args.get("success") == "sale" else "ai"


def sample_from_args(args, i, choices=()):
    """Read one sample's settings (s1_* or s2_*) from the Stats form. choices: custom choice tests."""
    p = f"s{i}_"
    submitted = bool(args.get("mode"))
    success, compare, problem = st.clean_outcomes(
        args.getlist(p + "success") if submitted else DEFAULT_SUCCESS,
        args.getlist(p + "compare") if submitted else DEFAULT_COMPARE)
    by_sale = success_source(args) == "sale"
    if by_sale:
        problem = None
    people = [x for x in args.getlist(p + "people") if x]
    chosen_purposes = [x for x in args.getlist(p + "purpose") if x in PURPOSES]
    chosen_sale_types = [x for x in args.getlist(p + "sale_type") if x in SALE_TYPES and x != NO_SALE]
    purpose_conf = args.get(p + "purpose_conf", "")
    purpose_conf = purpose_conf if purpose_conf in PURPOSE_CONFIDENCE else ""
    exclude = args.get(p + "people_mode") == "exclude"
    start_txt, end_txt = args.get(p + "start", ""), args.get(p + "end", "")
    who = "Everyone" if not people else ("Everyone except " if exclude else "") + ", ".join(people)
    when = f"{start_txt or 'start'} to {end_txt or 'latest'}" if (start_txt or end_txt) else "all dates"
    tool_filter, filter_text = None, ""
    f_tool, f_op = args.get(p + "filter_tool", ""), args.get(p + "filter_op", "ge")
    field = FIELDS_BY_COLUMN.get(f_tool)
    if field is not None and field.kind == "count" and f_op in ("ge", "le", "eq"):
        try:
            f_value = int(args.get(p + "filter_value", ""))
        except ValueError:
            f_value = None
        if f_value is not None and f_value >= 0:
            tool_filter = (f_tool, f_op, f_value)
            filter_text = f" · {field.label} {dict(ge='at least', le='at most', eq='exactly')[f_op]} {f_value}"
    if chosen_sale_types:
        filter_text += " · " + ", ".join(chosen_sale_types)
    if chosen_purposes:
        filter_text += " · " + ", ".join(chosen_purposes)
    if purpose_conf:
        filter_text += f" · purpose confidence {PURPOSE_CONFIDENCE[purpose_conf][0]}"
    custom_value, custom_filter = args.get(p + "custom", ""), None
    col, _, answer = custom_value.partition("|")
    test = next((t for t in choices if t["column"] == col and answer in t["answers"]), None)
    if test:
        custom_filter = (col, answer)
        filter_text += f" · {test['name']}: {answer}"
    return {"purposes": chosen_purposes, "sale_types": chosen_sale_types, "purpose_conf": purpose_conf, "people": people, "exclude": exclude, "start": parse_date(start_txt), "end": parse_date(end_txt, True),
            "success": success, "compare": compare, "problem": problem, "tool_filter": tool_filter,
            "custom": custom_value if custom_filter else "", "custom_filter": custom_filter,
            "filter_tool": f_tool, "filter_op": f_op, "filter_value": args.get(p + "filter_value", ""),
            "label": SALE_LABEL if by_sale else (st.describe_outcome(success, compare) if not problem else ""),
            "summary": f"{who} · {when}{filter_text}"}


# Stats choice -> (description, the AI's purpose confidence levels kept)
PURPOSE_CONFIDENCE = {"medium": ("Medium or High", ("High", "Medium")), "high": ("High only", ("High",))}

COMPARE_MODES = ("before_after", "cohorts", "compare")
SAMPLE_NAMES = {"before_after": ("Before", "After"), "cohorts": ("Cohort 1", "Cohort 2")}
# What the second sample sets for itself; everything else is copied from the first.
OWN_SETTINGS = {"before_after": ("start", "end"), "cohorts": ("people", "people_mode")}


def second_sample_args(args, mode):
    """Before and after: the same people, filter and success, different dates.
    Cohorts: different people, the same dates, filter and success. Compare samples: all separate."""
    own = OWN_SETTINGS.get(mode)
    if not own:
        return args
    merged = MultiDict(args)
    for key in list(merged.keys()):
        if key.startswith("s2_") and key[3:] not in own:
            merged.poplist(key)
    for key in args.keys():
        if key.startswith("s1_") and key[3:] not in own:
            merged.setlist("s2_" + key[3:], args.getlist(key))
    return merged


def sample_dataset(sample, common):
    return st.build_dataset(engine(), sample["start"], sample["end"], success=sample["success"],
                            compare=sample["compare"], people=sample["people"],
                            exclude_people=sample["exclude"], tool_filter=sample["tool_filter"],
                            purposes=sample["purposes"], sale_types=sample["sale_types"],
                            custom_filter=sample["custom_filter"],
                            purpose_confidence=PURPOSE_CONFIDENCE.get(sample["purpose_conf"], ("", None))[1],
                            **common)


@bp.route("/stats")
@login_required
def stats_page():
    args = request.args
    mode = args.get("mode", "")
    if mode == "tools":            # the old "Compare tool use only" option, now part of every comparison
        mode = "compare"
    unit = "lead" if args.get("unit") == "lead" else "call"
    common = {"direction": args.get("direction") or None, "min_duration": int_arg(args, "min_duration"),
              "unit": unit, "per_10_minutes": args.get("rate") == "per10", "success_source": success_source(args)}
    custom_values, custom_tools, custom_choices = ct.stats_columns(engine())
    common.update(custom=custom_values, custom_tools=custom_tools)
    split_by = next((t for t in custom_choices if t["column"] == args.get("breakdown")), None)
    try:
        threshold = float(args.get("threshold", st.DEFAULT_THRESHOLD))
    except ValueError:
        threshold = st.DEFAULT_THRESHOLD
    if threshold not in st.THRESHOLDS:
        threshold = st.DEFAULT_THRESHOLD
    s1 = sample_from_args(args, 1, custom_choices)
    s2 = sample_from_args(second_sample_args(args, mode), 2, custom_choices)
    with engine().connect() as conn:
        salespeople = list(conn.execute(select(calls.c.salesperson).where(calls.c.salesperson.isnot(None))
                                        .distinct().order_by(calls.c.salesperson)).scalars())
    result, problems, split = None, [], None
    if mode == "behaviours":
        problems = [s1["problem"]] if s1["problem"] else []
        if not problems:
            df = sample_dataset(s1, common)
            result = st.run_behaviour_tests(df, s1["label"], threshold)
            split = st.breakdown(df, split_by["column"]) if split_by else None
    elif mode == "regression":
        problems = [s1["problem"]] if s1["problem"] else []
        if not problems:
            df = sample_dataset(s1, common)
            result = st.run_regressions(df, s1["label"], threshold,
                                        control_length=args.get("control_length") == "1")
            split = st.breakdown(df, split_by["column"]) if split_by else None
    elif mode in COMPARE_MODES:
        problems = [f"{name}: {s['problem']}" for name, s in zip(SAMPLE_NAMES.get(mode, ("Sample 1", "Sample 2")),
                                                                 (s1, s2)) if s["problem"]]
        if not problems:
            result = st.run_comparison(sample_dataset(s1, common), sample_dataset(s2, common),
                                       s1["label"], s2["label"], threshold)
    return render_template("stats.html", mode=mode, unit=unit, result=result, args=args, s1=s1, s2=s2,
                           threshold=threshold, thresholds=st.THRESHOLDS, per10=args.get("rate") == "per10",
                           trend="straight",                 # each graph starts straight; its own menu changes it
                           salespeople=salespeople, outcomes=st.RELEVANT, purposes=PURPOSES, problems=problems,
                           sale_types=[t for t in SALE_TYPES if t != NO_SALE],
                           success_source=success_source(args), compare_modes=COMPARE_MODES,
                           crm_available=_crm_available(),
                           names=SAMPLE_NAMES.get(mode, ("Sample 1", "Sample 2")),
                           count_fields=[f for f in ALL_FIELDS if f.kind == "count"],
                           custom_choices=custom_choices, custom_tools=custom_tools, split_by=split_by, split=split)


# ---------------------------------------------------------------- custom tests

CUSTOM_PURPOSES = []      # none ticked = every sales conversation (Not Sales and Not Relevant are always left out)


@bp.route("/custom")
@login_required
def custom_page():
    tests = ct.all_tests(engine())
    with engine().connect() as conn:
        answered = {t["id"]: len(ct.current_answers(conn, t)) for t in tests}
    return render_template("custom.html", tests=tests, answered=answered, kinds=ct.KINDS, qtypes=ct.QTYPES,
                           status=ct.runner.status(), purposes=PURPOSES, default_purposes=CUSTOM_PURPOSES,
                           api_ready=LLMClient().ready(), edit=None)


@bp.route("/custom/new", methods=["POST"])
@login_required
def custom_new():
    test, problem = ct.check_test(request.form)
    if problem:
        flash(problem, "error")
        return redirect(url_for("main.custom_page"))
    with engine().begin() as conn:
        new_id = conn.execute(custom_tests.insert().values(**test)).inserted_primary_key[0]
    flash(f"Saved \"{test['name']}\". Try it on a few conversations first.", "ok")
    return redirect(url_for("main.custom_test_page", test_id=new_id))


@bp.route("/custom/<int:test_id>")
@login_required
def custom_test_page(test_id):
    test = ct.get_test(engine(), test_id) or abort(404)
    return render_template("custom_test.html", test=test, summary=ct.summary(engine(), test), kinds=ct.KINDS,
                           qtypes=ct.QTYPES, status=ct.runner.status(), purposes=PURPOSES,
                           default_purposes=CUSTOM_PURPOSES, api_ready=LLMClient().ready(),
                           prompt=ct.build_prompt(test) if test["kind"] != "phrase" else None,
                           version=ct.version(test))


@bp.route("/custom/<int:test_id>/edit", methods=["POST"])
@login_required
def custom_edit(test_id):
    ct.get_test(engine(), test_id) or abort(404)
    test, problem = ct.check_test(request.form)
    if problem:
        flash(problem, "error")
    else:
        with engine().begin() as conn:
            conn.execute(custom_tests.update().where(custom_tests.c.id == test_id).values(**test))
        flash("Saved. If the wording changed, earlier answers are kept but Stats uses only answers to the new "
              "wording, so run it again.", "ok")
    return redirect(url_for("main.custom_test_page", test_id=test_id))


@bp.route("/custom/<int:test_id>/delete", methods=["POST"])
@login_required
def custom_delete(test_id):
    with engine().begin() as conn:
        conn.execute(custom_answers.delete().where(custom_answers.c.test_id == test_id))
        conn.execute(custom_tests.delete().where(custom_tests.c.id == test_id))
    flash("Test and its answers deleted.", "ok")
    return redirect(url_for("main.custom_page"))


@bp.route("/custom/<int:test_id>/run", methods=["POST"])
@login_required
def custom_run(test_id):
    test = ct.get_test(engine(), test_id) or abort(404)
    f = request.form
    ok, message = ct.runner.start(engine(), test, overwrite=f.get("overwrite") == "1",
                                  purposes=[x for x in f.getlist("purpose") if x in PURPOSES],
                                  min_duration=int_arg(f, "min_duration"), limit=int_arg(f, "limit") or None,
                                  start=parse_date(f.get("start")), end=parse_date(f.get("end"), end=True))
    flash(message, "ok" if ok else "error")
    return redirect(url_for("main.custom_test_page", test_id=test_id))


@bp.route("/custom/stop", methods=["POST"])
@login_required
def custom_stop():
    ct.runner.stop()
    flash("Stopping after the conversations in progress finish.", "ok")
    return redirect(request.referrer or url_for("main.custom_page"))


@bp.route("/api/custom-progress")
@login_required
def custom_progress():
    return jsonify(ct.runner.status())


@bp.route("/custom/<int:test_id>/answers.csv")
@login_required
def custom_export(test_id):
    test = ct.get_test(engine(), test_id) or abort(404)
    buf = io.StringIO()
    w = csv.writer(buf)
    rows = ct.summary(engine(), test)["all"]
    # The test first, so a saved download still says what was asked (a later edit changes the test).
    w.writerow(["Test", test["name"]])
    w.writerow(["Kind", ct.KINDS[test["kind"]]])
    w.writerow(["Phrases" if test["kind"] == "phrase" else "Question", test["question"] or ""])
    if test["kind"] == "choice":
        w.writerow(["Answers", ", ".join(ct.options(test))])
    if test.get("qtype"):
        w.writerow(["Only question type", test["qtype"]])
    w.writerow(["Model", ", ".join(sorted({r["model"] for r in rows if r["model"]}))])
    w.writerow(["Wording version", ct.version(test)])
    w.writerow(["Downloaded", to_local(datetime.now(timezone.utc).replace(tzinfo=None)).strftime("%Y-%m-%d %H:%M")])
    w.writerow([])
    w.writerow(["call_id", "started_at_local", "answer", "count", "evidence"])
    for r in rows:
        w.writerow([r["call_id"], to_local(r["started_at"]).strftime("%Y-%m-%d %H:%M:%S") if r["started_at"] else "",
                    r["answer"] or "", "" if r["count"] is None else r["count"], r["evidence"] or ""])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=custom_test_{test_id}.csv"})


# ---------------------------------------------------------------- admin

@bp.route("/admin")
@login_required
def admin():
    with engine().connect() as conn:
        rows = conn.execute(select(users.c.id, users.c.email, users.c.created_at, users.c.last_login)
                            .order_by(users.c.email)).mappings().all()
    return render_template("admin.html", users=rows)


DATA_TABLES = (("calls", calls), ("analyses", analyses), ("classifications", classifications), ("errors", errors))


def table_csv(conn, table):
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow([c.name for c in table.columns])
    for row in conn.execute(select(table).order_by(table.c[list(table.columns.keys())[0]])):
        writer.writerow(["" if v is None else v for v in row])
    return out.getvalue()


@bp.route("/analyses/export.csv")
@login_required
def analyses_export():
    """Every analysis result (all prompt versions and temperatures), one row per result."""
    with engine().connect() as conn:
        body = table_csv(conn, analyses)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return Response(body, mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=analyses-{stamp}.csv"})


@bp.route("/admin/export.zip")
@login_required
def admin_export():
    """Every imported call and every analysis result (all prompt versions), one CSV per table, zipped."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf, engine().connect() as conn:
        for name, table in DATA_TABLES:
            zf.writestr(f"{name}.csv", table_csv(conn, table))
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    return Response(buf.getvalue(), mimetype="application/zip",
                    headers={"Content-Disposition": f"attachment; filename=mf-sales-data-{stamp}.zip"})


@bp.route("/admin/users/add", methods=["POST"])
@login_required
def admin_add_user():
    email = (request.form.get("email") or "").strip().lower()
    password = request.form.get("password") or ""
    if "@" not in email:
        flash("Enter a valid email address.", "error")
    elif (problem := password_problem(password)):
        flash(problem, "error")
    else:
        with engine().begin() as conn:
            if conn.execute(select(users.c.id).where(users.c.email == email)).first():
                flash(f"{email} already has an account.", "error")
            else:
                conn.execute(users.insert().values(email=email, password_hash=hash_password(password)))
                flash(f"Added {email}.", "ok")
    return redirect(url_for("main.admin"))


@bp.route("/admin/users/<int:user_id>/delete", methods=["POST"])
@login_required
def admin_delete_user(user_id):
    if user_id == g.user["id"]:
        flash("You cannot delete your own account.", "error")
    else:
        with engine().begin() as conn:
            conn.execute(users.delete().where(users.c.id == user_id))
        flash("User deleted.", "ok")
    return redirect(url_for("main.admin"))


@bp.route("/admin/users/<int:user_id>/password", methods=["POST"])
@login_required
def admin_set_password(user_id):
    password = request.form.get("password") or ""
    if (problem := password_problem(password)):
        flash(problem, "error")
    else:
        with engine().begin() as conn:
            conn.execute(users.update().where(users.c.id == user_id).values(password_hash=hash_password(password)))
        flash("Password updated.", "ok")
    return redirect(url_for("main.admin"))


@bp.route("/account", methods=["GET", "POST"])
@login_required
def account():
    if request.method == "POST":
        current, new = request.form.get("current") or "", request.form.get("new") or ""
        if not attempt_login(engine(), g.user["email"], current, client_ip()):
            flash("Your current password is incorrect.", "error")
        elif (problem := password_problem(new)):
            flash(problem, "error")
        else:
            with engine().begin() as conn:
                conn.execute(users.update().where(users.c.id == g.user["id"])
                             .values(password_hash=hash_password(new)))
            flash("Your password has been changed.", "ok")
            return redirect(url_for("main.account"))
    return render_template("account.html")


@bp.app_template_filter("dt")
def format_dt(value):
    """Stored UTC time shown in local time."""
    return to_local(value).strftime("%d %b %Y %H:%M") if value else ""


@bp.app_template_filter("label")
def field_label(column):
    f = FIELDS_BY_COLUMN.get(column)
    return f.label if f else column
