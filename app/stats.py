"""Chi-squared and sample comparison stats.

Every behaviour is read from its exact column (see fields.py); there is no name matching.
The outcome comes from the AI call classification. Each sample says which outcomes count as
success (1) and which they are compared with (0), for example Committed vs Buy In, or
Committed or Buy In vs Follow Up. Conversations with any other outcome, Not Relevant, or no
classification yet are left out of that sample.
"""
import math

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist, chi2_contingency, mannwhitneyu, norm
from sqlalchemy import and_, case, func, or_, select

from .db import analyses, calls, classifications, conversation_info, latest
from .sequence import ON_BOARD
from .fields import FIELDS_BY_COLUMN, STAT_FIELDS, Field

# Derived in the stats from stored counts (no AI): share of the Salesperson's sentences that are questions.
QUESTION_SHARE = Field("question_share", "Question share (%)", "ratio")
TOOLS = STAT_FIELDS + [QUESTION_SHARE]


def tools_in(*frames):
    """The tools present as columns in every given DataFrame, including custom count tests
    (build_dataset keeps their Fields in df.attrs["custom_tools"])."""
    extra = {f.column: f for df in frames for f in df.attrs.get("custom_tools", [])}
    return [f for f in TOOLS + list(extra.values()) if all(f.column in df.columns for df in frames)]

MIN_SAMPLE = 30
THRESHOLDS = (0.05, 0.10, 0.20, 0.30)
DEFAULT_THRESHOLD = 0.20
RELEVANT = ("Committed", "Buy In", "Follow Up", "No Commitment")


def join_or(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def describe_outcome(success, compare):
    """e.g. 'Committed or Buy In vs Follow Up'."""
    return f"{join_or(success)} vs {join_or(compare)}"


def clean_outcomes(success, compare):
    """Validate the two outcome groups. Returns (success, compare, problem)."""
    success = [o for o in RELEVANT if o in (success or [])]
    compare = [o for o in RELEVANT if o in (compare or []) and o not in success]
    if not success:
        return success, compare, "Choose at least one outcome that counts as success."
    if not compare:
        return success, compare, "Choose at least one different outcome to compare with."
    return success, compare, None


def stars(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def confidence_pct(p):
    """Confidence (100 x (1 - p)) for display: a whole number, except that it never rounds up to 100,
    so p = 0.0041 shows 99.6 and anything above 99.9 shows 99.9."""
    c = 100 * (1 - p)
    whole = round(c)
    return whole if whole < 100 else min(99.9, round(c, 1))


def benjamini_hochberg(pvalues):
    """Adjusted p-values (q) controlling the false discovery rate across many tests."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out.tolist()


# ---------------------------------------------------------------- data

def build_dataset(engine, start=None, end=None, direction=None, min_duration=0, unit="call",
                  success=("Committed",), compare=None, people=None, exclude_people=False,
                  per_10_minutes=False, tool_filter=None, success_source="ai", purposes=None, sale_types=None,
                  purpose_confidence=None, exclude_unqualified=True, custom=None, custom_tools=None,
                  custom_filter=None):
    """One row per conversation (or per lead) with numeric behaviour columns and 'outcome' (1/0).

    success: outcomes coded 1. compare: outcomes coded 0 (default: every other relevant outcome).
    Conversations with an outcome in neither group are left out.
    people: salespeople to include (or, with exclude_people=True, to leave out). None/empty = everyone.
    For unit="lead", behaviours are averaged over the lead's conversations and outcome = 1 if any was a success.
    per_10_minutes: count tools become uses per 10 minutes of conversation (count / duration x 600 s),
    so long calls do not score high just for being long. Yes/no tools are unchanged.
    tool_filter: (column, op, value) keeps only conversations whose total count for that tool is
    at least ("ge"), at most ("le") or exactly ("eq") value.
    success_source: "ai" uses the AI review outcome with success/compare; "sale" uses the CRM: a
    conversation is a success if any of its calls has SaleAfterCall = 1 (the lead bought after the call)
    or HasSale = 1 with SaleAfterCall = 0 (sold on the call). Conversations with no sale data are left
    out. success/compare are ignored for "sale".
    purposes: keep only conversations the AI review gave one of these purposes (None/empty = all,
    including conversations reviewed before purpose was added).
    sale_types: keep only conversations the AI review gave one of these Sale Types, e.g. ("Upsell",)
    (None/empty = all: new business, upsells and retention together).
    purpose_confidence: keep only conversations whose purpose the AI gave at one of these confidence
    levels, e.g. ("High",) (None = any).
    exclude_unqualified: leave out conversations the AI review marked Qualified = No (the matter was
    not one Pay Advantage can serve), so they never count as a fail. Yes and Ignored (not
    discussed) stay in. On by default; the Stats
    page always uses it. Conversations reviewed before this was added are kept.
    custom: {column: {call_id: value}} answers to custom tests (custom.py), added as columns.
    custom_tools: Fields for the custom count tests, analysed like the other tools.
    custom_filter: (column, answer) keeps only conversations whose custom test answer is that one.
    """
    custom, custom_tools = custom or {}, list(custom_tools or [])
    success = tuple(success)
    compare = tuple(compare) if compare else tuple(o for o in RELEVANT if o not in success)
    a = latest(analyses)
    c = latest(classifications)
    conv = conversation_info()
    duration = func.coalesce(conv.c.conv_duration_s, calls.c.duration_s)
    by_sale = success_source == "sale"
    # Rob (2 Dec 2026): HasSale = 1 with SaleAfterCall = 0 means sold on the call, and counts as a sale
    # alongside SaleAfterCall = 1 (sold after it). A sale that was later cancelled still counts.
    sold_flag = case((or_(calls.c.sale_after_call == 1,
                          and_(calls.c.has_sale == 1, calls.c.sale_after_call == 0)), 1), else_=0)
    sale = (select(calls.c.conversation_id.label("sale_conv"), func.max(sold_flag).label("sold"),
                   func.count(calls.c.sale_after_call).label("known"), func.max(calls.c.sale_amount).label("amount"))
            .where(calls.c.conversation_id.isnot(None)).group_by(calls.c.conversation_id).subquery())
    cols = [calls.c.call_id, calls.c.lead_id, calls.c.started_at, calls.c.salesperson,
            c.c.outcome.label("ai_outcome"), sale.c.sold, sale.c.amount,
            duration.label("duration_s"), calls.c.direction] + [a.c[f.column] for f in STAT_FIELDS]
    joined = calls.join(a, a.c.call_id == calls.c.call_id)
    joined = joined.outerjoin(c, c.c.call_id == calls.c.call_id) if by_sale else joined.join(c, c.c.call_id == calls.c.call_id)
    joined = joined.outerjoin(conv, conv.c.conv_id == calls.c.call_id).outerjoin(sale, sale.c.sale_conv == calls.c.call_id)
    q = select(*cols).select_from(joined)
    if purposes:
        q = q.where(c.c.purpose.in_(tuple(purposes)))
    if sale_types:
        q = q.where(c.c.sale_type.in_(tuple(sale_types)))
    if purpose_confidence:
        q = q.where(c.c.purpose_confidence.in_(tuple(purpose_confidence)))
    if ON_BOARD not in (purposes or ()):      # calls after a sale are not selling: left out unless chosen
        q = q.where(or_(c.c.purpose.is_(None), c.c.purpose != ON_BOARD))
    if exclude_unqualified:
        q = q.where(or_(c.c.qualified.is_(None), c.c.qualified != "No"))
    if by_sale:
        q = q.where(sale.c.known > 0, or_(c.c.outcome.is_(None), c.c.outcome != "Not Relevant"))
    else:
        q = q.where(c.c.outcome.in_(success + compare))
    if people:
        q = q.where(calls.c.salesperson.notin_(people) if exclude_people else calls.c.salesperson.in_(people))
    if start:
        q = q.where(calls.c.started_at >= start)
    if end:
        q = q.where(calls.c.started_at < end)
    if direction:
        q = q.where(calls.c.direction == direction)
    if min_duration:
        q = q.where(duration >= min_duration)
    if tool_filter:
        column, op, value = tool_filter
        f = FIELDS_BY_COLUMN.get(column)
        if f is not None and f.kind == "count" and op in ("ge", "le", "eq"):
            col = a.c[column]
            q = q.where(col >= value if op == "ge" else col <= value if op == "le" else col == value)
    with engine.connect() as conn:
        rows = conn.execute(q).mappings().all()

    records = []
    for r in rows:
        rec = {"call_id": r["call_id"], "lead_id": r["lead_id"], "started_at": r["started_at"],
               "salesperson": r["salesperson"], "duration_s": r["duration_s"],
               "outcome": (1 if r["sold"] else 0) if by_sale else (1 if r["ai_outcome"] in success else 0),
               "sale_amount": r["amount"]}
        ten_minutes = (r["duration_s"] or 0) / 600.0
        for f in STAT_FIELDS:
            value = f.to_number(r[f.column])
            if per_10_minutes and f.kind == "count" and value is not None:
                value = value / ten_minutes if ten_minutes > 0 else None
            rec[f.column] = value
        for col, answers in custom.items():
            value = answers.get(r["call_id"])
            if per_10_minutes and value is not None and any(f.column == col for f in custom_tools):
                value = value / ten_minutes if ten_minutes > 0 else None
            rec[col] = value
        records.append(rec)
    df = pd.DataFrame.from_records(records, columns=["call_id", "lead_id", "started_at", "salesperson",
                                                    "duration_s", "outcome", "sale_amount"]
                                   + [f.column for f in STAT_FIELDS] + list(custom))
    for f in custom_tools:
        df[f.column] = pd.to_numeric(df[f.column], errors="coerce")
    if custom_filter:
        df = df[df[custom_filter[0]] == custom_filter[1]].copy()
    for f in STAT_FIELDS:
        df[f.column] = pd.to_numeric(df[f.column], errors="coerce")
    talk = df["pull_questions"] + df["push_statements"]
    df["question_share"] = (100.0 * df["pull_questions"] / talk).where(talk > 0)
    if unit == "lead":
        df = df[df["lead_id"].notna()]
        if df.empty:
            return df
        agg = {f.column: "mean" for f in TOOLS + custom_tools}
        agg.update({col: "first" for col in custom if col not in agg})
        agg.update(outcome="max", started_at="min", call_id="count", salesperson="first", duration_s="sum",
                   sale_amount="max")
        df = df.groupby("lead_id", as_index=False).agg(agg).rename(columns={"call_id": "calls"})
    df.attrs["custom_tools"] = custom_tools
    return df


def breakdown(df, column):
    """Success rate for each answer to a custom choice test, each tested against all the other answers
    (chi-squared with Yates correction, or Fisher's exact test when a cell is small)."""
    from scipy.stats import fisher_exact
    if column not in df.columns:
        return None
    d = df[df[column].notna()]
    rows = []
    for answer, g in d.groupby(column):
        rest = d[d[column] != answer]
        s, n, rs, rn = int(g["outcome"].sum()), len(g), int(rest["outcome"].sum()), len(rest)
        p = None
        if n and rn:
            table = [[s, n - s], [rs, rn - rs]]
            try:
                chi2, p, dof, expected = chi2_contingency(table, correction=True)
                if (expected < 5).any():
                    p = fisher_exact(table)[1]
            except ValueError:
                p = None
        rows.append({"answer": answer, "n": n, "successes": s, "rate": 100.0 * s / n if n else 0,
                     "rest_rate": 100.0 * rs / rn if rn else None,
                     "confidence": None if p is None or math.isnan(p) else confidence_pct(p)})
    rows.sort(key=lambda r: -r["n"])
    n = len(d)
    return {"rows": rows, "n": n, "overall": 100.0 * d["outcome"].sum() / n if n else 0,
            "missing": len(df) - n}


# ---------------------------------------------------------------- logistic regression

def logistic_fit(X, y, max_iter=100, tol=1e-8):
    """Maximum-likelihood logistic regression by Newton-Raphson. X must include an intercept column.

    Returns (coefficients, log-likelihood, converged).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    beta = np.zeros(X.shape[1])
    converged = False
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        w = np.clip(p * (1 - p), 1e-10, None)
        hessian = X.T @ (X * w[:, None])
        step = np.linalg.solve(hessian + 1e-9 * np.eye(X.shape[1]), X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    p = np.clip(1.0 / (1.0 + np.exp(-(X @ beta))), 1e-12, 1 - 1e-12)
    loglik = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return beta, loglik, converged and np.all(np.abs(beta) < 50)


def regression_for_tool(df, column, control_length=False, elbow=None):
    is_ratio = column == QUESTION_SHARE.column
    """Chance of success as a function of one count tool (optionally holding call length constant).

    Likelihood-ratio test against the model without the tool. Predictions are at the tool's 10th,
    50th and 90th percentiles (and at the median call length when controlling for it).
    """
    cols = [column, "outcome"] + (["duration_s"] if control_length else [])
    data = df[cols].dropna()
    if control_length:
        data = data[data["duration_s"] > 0]
    if len(data) < 20 or data[column].nunique() < 2 or data["outcome"].nunique() < 2:
        return None
    x = data[column].to_numpy(dtype=float)
    y = data["outcome"].to_numpy(dtype=float)
    ones = np.ones(len(x))
    base = [ones]
    if control_length:
        log_minutes = np.log(data["duration_s"].to_numpy(dtype=float) / 60.0)
        base.append(log_minutes)
    X_null = np.column_stack(base)
    X_full = np.column_stack(base + [x])
    _, ll_null, ok_null = logistic_fit(X_null, y)
    beta, ll_full, ok_full = logistic_fit(X_full, y)
    lr = max(0.0, 2 * (ll_full - ll_null))
    p = float(chi2_dist.sf(lr, 1))
    slope = float(beta[-1])

    def predict(value):
        row = [1.0] + ([float(np.median(log_minutes))] if control_length else []) + [value]
        return round(float(100.0 / (1.0 + np.exp(-float(np.dot(beta, row))))), 1)

    low, mid, high = (float(np.percentile(x, q)) for q in (10, 50, 90))
    result = {"n": int(len(x)), "odds_ratio": round(float(np.exp(slope)), 3), "p": p, "lr": round(lr, 2),
              "low": round(low, 2), "mid": round(mid, 2), "high": round(high, 2),
              "pred_low": predict(low), "pred_mid": predict(mid), "pred_high": predict(high),
              "direction": "Higher" if slope > 0 else "Lower", "stable": bool(ok_null and ok_full)}

    # Curve check: does adding uses² fit better than the straight line? (x is standardised for stability)
    result.update(curve_p=None, curve_shape=None, sweet_spot=None, low_point=None)
    curve_pred = None
    if np.unique(x).size >= 3 and x.std() > 0:
        xs = (x - x.mean()) / x.std()
        X_lin = np.column_stack(base + [xs])
        X_quad = np.column_stack(base + [xs, xs ** 2])
        _, ll_lin, _ = logistic_fit(X_lin, y)
        bq, ll_quad, ok_quad = logistic_fit(X_quad, y)
        curve_pred = 1.0 / (1.0 + np.exp(-(X_quad @ bq)))
        result["curve_p"] = float(chi2_dist.sf(max(0.0, 2 * (ll_quad - ll_lin)), 1))
        result["curve_shape"] = "peaks" if bq[-1] < 0 else "dips"
        if ok_quad and bq[-1] != 0:
            turning = x.mean() + x.std() * (-bq[-2] / (2 * bq[-1]))
            if x.min() < turning < x.max():
                # peaks: best number of uses (sweet spot); dips: worst number of uses (sour spot)
                result["sweet_spot" if bq[-1] < 0 else "low_point"] = round(float(turning), 1)

    step = step_fit(x, y, base, elbow) if elbow is not None and np.unique(x).size >= 3 else None
    step_pred = step.pop("pred") if step else None
    result["step"] = step

    # Residual check: actual vs straight-line predicted success in up to five groups from low to high use
    linear_pred = 1.0 / (1.0 + np.exp(-(X_full @ beta)))
    values = pd.Series(x)
    if values.nunique() <= 5:          # few distinct values: one group per value
        groups = values.rank(method="dense")
    else:                              # quintiles, keeping calls with equal use in the same group
        groups = pd.qcut(values, q=5, labels=False, duplicates="drop")
    bins = []
    for g in sorted(groups.unique()):
        m = (groups == g).to_numpy()
        bins.append({"from": round(float(x[m].min()), 1), "to": round(float(x[m].max()), 1), "n": int(m.sum()),
                     "actual": round(100.0 * float(y[m].mean()), 1),
                     "predicted": round(100.0 * float(linear_pred[m].mean()), 1),
                     "curve": None if curve_pred is None else round(100.0 * float(curve_pred[m].mean()), 1),
                     "step": None if step_pred is None else round(100.0 * float(step_pred[m].mean()), 1)})
    result["bins"] = bins

    # Success by exact number of uses: 0, 1, 2, 3, 4 and 5+ (whole-number counts only, not per-10-minute rates)
    result["by_count"] = None
    result["is_ratio"] = is_ratio
    if is_ratio:
        result["by_range"] = with_curve(ratio_bands(x, y, linear_pred),
                                        None if curve_pred is None else ratio_bands(x, y, curve_pred),
                                        None if step_pred is None else ratio_bands(x, y, step_pred))
    elif np.all(np.equal(np.mod(x, 1), 0)):
        by_count = []
        for k in range(6):
            m = (x >= 5) if k == 5 else (x == k)
            n_k = int(m.sum())
            by_count.append({"label": "5+" if k == 5 else str(k), "n": n_k,
                             "actual": round(100.0 * float(y[m].mean()), 1) if n_k else None,
                             "predicted": round(100.0 * float(linear_pred[m].mean()), 1) if n_k else None,
                             "curve": round(100.0 * float(curve_pred[m].mean()), 1)
                             if n_k and curve_pred is not None else None,
                             "step": round(100.0 * float(step_pred[m].mean()), 1)
                             if n_k and step_pred is not None else None})
        result["by_count"] = by_count
        result["by_range"] = (with_curve(range_bands(x, y, linear_pred),
                                         None if curve_pred is None else range_bands(x, y, curve_pred),
                                         None if step_pred is None else range_bands(x, y, step_pred))
                              if np.median(x) > 5 else None)
    else:
        result["by_range"] = None

    # None vs used: the "Used" trend option on each graph
    used = x > 0
    result["by_used"] = [
        {"label": label, "n": int(m.sum()), "actual": round(100.0 * float(y[m].mean()), 1) if m.any() else None,
         "predicted": None}
        for label, m in (("None", ~used), ("Used", used))]
    result["best_split"] = best_split(x, y)
    if is_ratio and result["best_split"]:
        result["best_split"]["at_display"] += "%"
    result["curve_label"] = curve_label(result, x, unit="%" if is_ratio else "")
    result["three"] = None if is_ratio else three_questions(x, y, base)
    result["steps"] = all_steps(x, y, base, chart_buckets(result))
    filled = [b for b in chart_buckets(result) if b["n"]]
    result["default_elbow"] = (len(filled) + 1) // 2 if len(filled) >= 2 else None   # 3 and 3 for six columns
    return result


def bucket_label(b):
    return b.get("label") or f"{b['from']:g}\u2013{b['to']:g}"


def bucket_masks(x, buckets):
    """Which conversations fall in each graph column, read back from the column labels."""
    masks = []
    for b in buckets:
        label = b.get("label")
        if label is None:                                   # five-group bins
            m = (x >= b["from"]) & (x <= b["to"])
        elif label == "None":
            m = x == 0
        elif label == "Used":
            m = x >= 1
        elif label.startswith("under "):
            m = x < float(label[6:].rstrip("%"))
        elif label.endswith("%+"):
            m = x >= float(label[:-2])
        elif label.endswith("%"):
            lo, hi = (float(v) for v in label[:-1].split("\u2013"))
            m = (x >= lo) & (x < hi)
        elif label.endswith("+"):
            m = x >= float(label[:-1])
        elif "\u2013" in label:
            lo, hi = (float(v) for v in label.split("\u2013"))
            m = (x >= lo) & (x <= hi)
        else:
            m = x == float(label)
        masks.append(m)
    return masks


def all_steps(x, y, base, buckets):
    """A step line for every possible elbow: after graph column 1, 2, ... (at least one column each side)."""
    masks = bucket_masks(x, buckets)
    filled = [i for i, b in enumerate(buckets) if b["n"]]
    steps = []
    for column in range(1, len(buckets)):
        if not any(i < column for i in filled) or not any(i >= column for i in filled):
            continue
        upper = column_upper(buckets[column - 1])
        if upper is None:
            continue
        fit = step_fit(x, y, base, upper)
        if not fit:
            continue
        pred = fit.pop("pred")
        fit.update(column=column, after_label=bucket_label(buckets[column - 1]),
                   values=[round(100.0 * float(pred[m].mean()), 1) if b["n"] and m.any() else None
                           for b, m in zip(buckets, masks)])
        steps.append(fit)
    return steps


def with_curve(bands, curve_bands, step_bands=None):
    """Copy the curved and step models' predictions into each band as 'curve' and 'step'."""
    for i, b in enumerate(bands):
        b["curve"] = curve_bands[i]["predicted"] if curve_bands else None
        b["step"] = step_bands[i]["predicted"] if step_bands else None
    return bands


def step_fit(x, y, base, elbow):
    """Two separate straight lines either side of the user's chosen elbow.

    Each side gets its own logistic regression with its own intercept and slope, so the trend can
    jump at the elbow (two cohorts) as well as change slope. A side with only one distinct value gets
    an intercept only (a flat line). Returns the odds multiplier per use on each side, the predicted
    success either side of the elbow (the jump), a likelihood-ratio p against a single straight line
    (2 extra parameters), and per-conversation predictions. The elbow is never searched for.
    """
    left = x <= elbow
    right = ~left
    if left.sum() < 2 or right.sum() < 2:
        return None
    pred = np.empty(len(x))
    ll_total, ok_all, sides = 0.0, True, {}
    for name, m in (("below", left), ("above", right)):
        xs, ys = x[m], y[m]
        cols = [col[m] for col in base]
        has_slope = np.unique(xs).size >= 2
        X = np.column_stack(cols + ([xs] if has_slope else []))
        beta, ll, ok = logistic_fit(X, ys)
        pred[m] = 1.0 / (1.0 + np.exp(-(X @ beta)))
        ll_total += ll
        ok_all = ok_all and ok
        sides[name] = {"beta": beta, "cols": cols, "has_slope": has_slope, "x": xs}
    _, ll_line, _ = logistic_fit(np.column_stack(base + [x]), y)
    p = float(chi2_dist.sf(max(0.0, 2 * (ll_total - ll_line)), 2))

    def edge(side, value):
        """Predicted success at `value` uses on one side, at the side's typical call length."""
        d = sides[side]
        row = [1.0] + [float(np.median(c)) for c in d["cols"][1:]] + ([value] if d["has_slope"] else [])
        return round(float(100.0 / (1.0 + np.exp(-float(np.dot(d["beta"], row))))), 1)

    multiplier = {k: round(float(np.exp(d["beta"][-1])), 3) if d["has_slope"] else 1.0 for k, d in sides.items()}
    first_above = float(sides["above"]["x"].min())
    return {"elbow": float(elbow), "chosen": True, "below": multiplier["below"], "above": multiplier["above"],
            "at_elbow": edge("below", float(elbow)), "after_elbow": edge("above", first_above),
            "p": p, "confidence": confidence_pct(p), "stable": bool(ok_all), "pred": pred}


def ratio_bands(x, y, predicted, bands=6):
    """Percentage bands for a ratio tool, e.g. under 5% | 5-10% | ... | 25%+.

    Width (2, 5, 10 or 20 points) is the smallest for which the bands span the 5th to 95th percentile.
    The first band holds everything below its upper edge and the last everything at or above its lower edge.
    """
    p5, p95 = float(np.percentile(x, 5)), float(np.percentile(x, 95))
    width = next((w for w in (2, 5, 10, 20) if (np.floor(p5 / w) * w) + w * (bands - 1) >= p95), 20)
    start = float(np.floor(p5 / width) * width)
    out = []
    for i in range(bands):
        lo, hi = start + width * i, start + width * (i + 1)
        if i == 0:
            m, label = x < hi, f"under {hi:g}%"
        elif i == bands - 1:
            m, label = x >= lo, f"{lo:g}%+"
        else:
            m, label = (x >= lo) & (x < hi), f"{lo:g}\u2013{hi:g}%"
        n = int(m.sum())
        out.append({"label": label, "n": n,
                    "actual": round(100.0 * float(y[m].mean()), 1) if n else None,
                    "predicted": round(100.0 * float(predicted[m].mean()), 1) if n else None})
    return out


def three_questions(x, y, base):
    """Rob's three questions for a count tool.

    1. Did you do it at all?  Success with no use vs any use (2x2 chi-squared, Yates).
    2. If you did, is more better?  Logistic regression on the conversations that used it.
    3. Is there a sweet spot or a sour spot?  Curve check (uses squared) on those same conversations.
    `base` holds the intercept and, when call length is held constant, log minutes.
    """
    out = {"did": None, "more": None, "spot": None}
    used = x >= 1
    n_used, n_none = int(used.sum()), int((~used).sum())
    if n_used >= 5 and n_none >= 5:
        table = np.array([[y[used].sum(), n_used - y[used].sum()], [y[~used].sum(), n_none - y[~used].sum()]])
        if (table.sum(axis=0) > 0).all():
            p = float(chi2_contingency(table, correction=True)[1])
            out["did"] = {"none": round(100.0 * float(y[~used].mean()), 1), "used": round(100.0 * float(y[used].mean()), 1),
                          "n_none": n_none, "n_used": n_used, "p": p, "confidence": confidence_pct(p)}

    xu, yu = x[used], y[used]
    base_u = [col[used] for col in base]
    if n_used >= 20 and np.unique(xu).size >= 2 and np.unique(yu).size == 2:
        _, ll0, ok0 = logistic_fit(np.column_stack(base_u), yu)
        beta, ll1, ok1 = logistic_fit(np.column_stack(base_u + [xu]), yu)
        p = float(chi2_dist.sf(max(0.0, 2 * (ll1 - ll0)), 1))
        out["more"] = {"odds_ratio": round(float(np.exp(beta[-1])), 3), "p": p, "confidence": confidence_pct(p),
                       "direction": "more is better" if beta[-1] > 0 else "more is worse", "stable": bool(ok0 and ok1)}
        if np.unique(xu).size >= 3 and xu.std() > 0:
            xs = (xu - xu.mean()) / xu.std()
            _, ll_lin, _ = logistic_fit(np.column_stack(base_u + [xs]), yu)
            bq, ll_quad, ok = logistic_fit(np.column_stack(base_u + [xs, xs ** 2]), yu)
            pq = float(chi2_dist.sf(max(0.0, 2 * (ll_quad - ll_lin)), 1))
            spot = {"p": pq, "confidence": confidence_pct(pq), "label": None}
            if ok and bq[-1] != 0:
                turning = xu.mean() + xu.std() * (-bq[-2] / (2 * bq[-1]))
                if xu.min() < turning < xu.max():
                    position = (turning - xu.min()) / ((xu.max() - xu.min()) or 1)
                    if bq[-1] < 0:
                        spot["label"] = "levels off at higher use" if position > 0.8 else f"sweet spot ≈ {turning:.1f}"
                    else:
                        spot["label"] = "accelerates at higher use" if position < 0.2 else f"sour spot ≈ {turning:.1f}"
            out["spot"] = spot
    return out


def best_split(x, y, min_share=0.05):
    """The cut-off where success changes most between calls below it and calls at or above it.

    Each candidate leaves at least `min_share` of calls (and at least 10) on each side; the one with the
    largest chi-squared wins. Scanning many cut-offs makes the best one look stronger than a single
    pre-chosen test, so its p-value is optimistic.
    """
    values = np.unique(x)
    if values.size < 3:
        return None
    if values.size > 60:
        values = np.unique(np.percentile(x, np.linspace(5, 95, 60)).round())
    n, best = len(x), None
    floor = max(10, int(min_share * n))
    for t in values[1:]:
        above = x >= t
        n_above = int(above.sum())
        if n_above < floor or n - n_above < floor:
            continue
        table = np.array([[y[above].sum(), n_above - y[above].sum()],
                          [y[~above].sum(), (n - n_above) - y[~above].sum()]])
        if (table.sum(axis=0) == 0).any():
            continue
        chi2, p, _, _ = chi2_contingency(table, correction=True)
        if best is None or chi2 > best["chi2"]:
            best = {"at": float(t), "chi2": float(chi2), "p": float(p),
                    "below": round(100.0 * float(y[~above].mean()), 1), "above": round(100.0 * float(y[above].mean()), 1),
                    "n_below": n - n_above, "n_above": n_above}
    if best:
        best["at_display"] = f"{best['at']:g}"
    return best


def curve_label(r, x, unit=""):
    """Plain wording for the curve check, or None if there is no clear curve shape to report."""
    turning = r.get("sweet_spot") if r.get("sweet_spot") is not None else r.get("low_point")
    if r.get("curve_shape") is None or turning is None:
        return None
    span = float(x.max() - x.min()) or 1.0
    position = (turning - float(x.min())) / span
    if r["curve_shape"] == "peaks":
        return "levels off at higher use" if position > 0.8 else f"sweet spot ≈ {turning:g}{unit}"
    return "accelerates at higher use" if position < 0.2 else f"sour spot ≈ {turning:g}{unit}"


NICE_WIDTHS = (2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200, 250, 300, 400, 500, 1000)


def range_bands(x, y, predicted, bands=6, min_zero=30):
    """Success in round-number bands for high-count tools, e.g. 0 | 1-10 | 11-20 ... | 41+.

    Zero gets its own band when at least `min_zero` conversations have no uses; otherwise it is part
    of the first band (0-50). The other bands start at 1, with the smallest round width for which the
    closed bands reach the 90th percentile. The last band is open-ended: it holds every call above
    the previous band, so no call is dropped.
    """
    zero_band = int((x == 0).sum()) >= min_zero
    closed = bands - 1 - (1 if zero_band else 0)
    p90 = float(np.percentile(x, 90))
    width = next((w for w in NICE_WIDTHS if w * closed >= p90), NICE_WIDTHS[-1])

    def band(label, m):
        n = int(m.sum())
        return {"label": label, "n": n,
                "actual": round(100.0 * float(y[m].mean()), 1) if n else None,
                "predicted": round(100.0 * float(predicted[m].mean()), 1) if n else None}

    out = [band("0", x == 0)] if zero_band else []
    previous_hi = 0 if zero_band else None
    for i in range(closed):
        hi = width * (i + 1)
        if previous_hi is None:                       # no zero band: the first band includes zero
            out.append(band(f"0–{hi}", x <= hi))
        else:
            out.append(band(f"{previous_hi + 1}–{hi}", (x > previous_hi) & (x <= hi)))
        previous_hi = hi
    out.append(band(f"{previous_hi + 1}+", x > previous_hi))
    return out


def chart_buckets(r):
    """The columns the graph shows for a tool (same choice as the template)."""
    if r.get("by_count") and r["mid"] <= 5:
        return r["by_count"]
    return r.get("by_range") or r["bins"]


def column_upper(bucket):
    """Highest number of uses (or percentage) in a graph column, e.g. '21-30' -> 30, '3' -> 3, 'under 5%' -> 5."""
    label = str(bucket.get("label", ""))
    if "from" in bucket and "to" in bucket and not label:
        return float(bucket["to"])
    label = label.replace("%", "").replace("under ", "")
    if label.endswith("+"):
        return None
    return float(label.split("\u2013")[-1]) if label not in ("None", "Used") else None


def run_regressions(df, label="success", threshold=DEFAULT_THRESHOLD, control_length=False):
    """Logistic regression of success on each count tool."""
    results = []
    for f in tools_in(df):
        if f.kind not in ("count", "ratio"):
            continue
        r = regression_for_tool(df, f.column, control_length)
        if r:
            r.update(column=f.column, behaviour=f.label, p_display=fmt_p(r["p"]), stars=stars(r["p"]),
                     confidence=confidence_pct(r["p"]), significant=r["p"] < threshold,
                     curve_confidence=None if r["curve_p"] is None else confidence_pct(r["curve_p"]),
                     curve_found=r["curve_p"] is not None and r["curve_p"] < threshold)
            results.append(r)
    for r, q in zip(results, benjamini_hochberg([r["p"] for r in results])):
        r.update(q=q, q_display=fmt_p(q))
    results.sort(key=lambda r: r["p"])
    n = len(df)
    positive = int(df["outcome"].sum()) if n else 0
    return {"results": results, "n": n, "positive": positive, "negative": n - positive, "label": label,
            "control_length": control_length, "warnings": _warnings(n, positive, "The sample")}


# ---------------------------------------------------------------- tests

def split_high(values: pd.Series):
    """High (1) = above the median. If that leaves one group, use at-or-above. None if no split."""
    median = float(values.median())
    high = (values > median).astype(int)
    if high.nunique() < 2:
        high = (values >= median).astype(int)
    if high.nunique() < 2:
        return None, median
    return high, median


def chi_square_2x2(high: pd.Series, outcome: pd.Series):
    """2x2 chi-squared (with Yates continuity correction) of high/low behaviour against outcome."""
    table = pd.crosstab(high, outcome).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    if (table.sum(axis=0) == 0).any() or (table.sum(axis=1) == 0).any():
        return None
    chi2, p, _, expected = chi2_contingency(table.values, correction=True)
    return {"table": table, "chi2": float(chi2), "p": float(p), "low_expected": bool((expected < 5).any())}


def behaviour_outcome_test(df, column):
    data = df[[column, "outcome"]].dropna()
    if len(data) < 5:
        return None
    high, median = split_high(data[column])
    if high is None:
        return None
    res = chi_square_2x2(high, data["outcome"].astype(int))
    if res is None:
        return None
    t = res["table"]
    n_high, n_low = int(t.loc[1].sum()), int(t.loc[0].sum())
    high_rate = 100.0 * t.loc[1, 1] / n_high
    low_rate = 100.0 * t.loc[0, 1] / n_low
    return {"chi2": round(res["chi2"], 2), "p": res["p"], "median": round(median, 2),
            "n_high": n_high, "n_low": n_low, "high_rate": round(high_rate, 1), "low_rate": round(low_rate, 1),
            "direction": "Higher" if high_rate > low_rate else "Lower",
            "low_expected": res["low_expected"]}


def run_behaviour_tests(df, label="success", threshold=DEFAULT_THRESHOLD):
    """Which behaviours are associated with success."""
    results = []
    for f in tools_in(df):
        r = behaviour_outcome_test(df, f.column)
        if r:
            results.append({"column": f.column, "behaviour": f.label, **r})
    for r, q in zip(results, benjamini_hochberg([r["p"] for r in results])):
        r["q"] = q
        r["p_display"], r["q_display"] = fmt_p(r["p"]), fmt_p(q)
        r["stars"] = stars(r["p"])
        r["confidence"] = confidence_pct(r["p"])
        r["significant"] = r["p"] < threshold
    results.sort(key=lambda r: r["p"])
    findings = []
    for r in results:
        if r["p"] >= threshold:
            continue
        more = r["direction"] == "Higher"
        hi, lo = (r["high_rate"], r["low_rate"]) if more else (r["low_rate"], r["high_rate"])
        findings.append(f"Success was more likely with {'more' if more else 'less'} "
                        f"{r['behaviour'].lower()} ({hi:.0f}% vs {lo:.0f}%, {r['confidence']}% confidence)")
    n = len(df)
    positive = int(df["outcome"].sum()) if n else 0
    return {"results": results, "findings": findings, "n": n, "positive": positive, "negative": n - positive,
            "label": label, "warnings": _warnings(n, positive, "The sample")}


MIN_USED = 10     # fewer conversations than this using a tool, across both samples: not used enough to analyse
MIN_SPLIT = 5     # fewer than this on one side of the high/low split: link to success can't be measured


def mann_whitney(a: pd.Series, b: pd.Series):
    a, b = a.dropna(), b.dropna()
    if len(a) < 3 or len(b) < 3:
        return None
    if pd.concat([a, b]).nunique() < 2:
        return 1.0
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def run_comparison(df1, df2, label1="success", label2="success", threshold=DEFAULT_THRESHOLD):
    """S1 vs S2: does tool use differ, do success rates differ, and which tools matter."""
    n1, n2 = len(df1), len(df2)
    s1_pos, s2_pos = int(df1["outcome"].sum()), int(df2["outcome"].sum())
    s1_rate = 100.0 * s1_pos / n1 if n1 else 0.0
    s2_rate = 100.0 * s2_pos / n2 if n2 else 0.0
    outcome_p = None
    table = np.array([[s1_pos, n1 - s1_pos], [s2_pos, n2 - s2_pos]])
    if n1 and n2 and (table.sum(axis=0) > 0).all():
        outcome_p = float(chi2_contingency(table, correction=True)[1])

    combined = pd.concat([df1, df2], ignore_index=True)
    diffs, corrs, thin = [], [], []
    for f in tools_in(df1, df2):
        used = int((combined[f.column].dropna() > 0).sum())
        p = mann_whitney(df1[f.column], df2[f.column]) if used >= MIN_USED else None
        if p is None:
            thin.append({"column": f.column, "behaviour": f.label, "used": used})
        else:
            m1, m2 = df1[f.column].mean(), df2[f.column].mean()
            diffs.append({"column": f.column, "behaviour": f.label, "s1_mean": round(float(m1), 2),
                          "s2_mean": round(float(m2), 2), "diff": round(float(m1 - m2), 2), "p": p,
                          "direction": "S1 higher" if m1 > m2 else "S2 higher" if m2 > m1 else "Equal"})
        r = behaviour_outcome_test(combined, f.column)
        if r and min(r["n_high"], r["n_low"]) >= MIN_SPLIT:
            corrs.append({"column": f.column, "behaviour": f.label, **r})
    for group in (diffs, corrs):
        for r, q in zip(group, benjamini_hochberg([r["p"] for r in group])):
            r.update(q=q, p_display=fmt_p(r["p"]), q_display=fmt_p(q), stars=stars(r["p"]),
                     significant=r["p"] < threshold, confidence=confidence_pct(r["p"]))

    # a direction (> or <) only when the difference passes the confidence level; otherwise ≈
    outcome_differs = outcome_p is not None and outcome_p < threshold
    success_cmp = (">" if s1_rate > s2_rate else "<") if outcome_differs and s1_rate != s2_rate else "≈"
    success_text = ("Yes: S1 " if success_cmp != "≈" else "No: S1 ") + success_cmp + " S2"
    corr_by_col = {r["column"]: r for r in corrs}

    def effective(column):
        """Table 2's verdict for this tool: is high use linked to success (both samples combined)?"""
        r = corr_by_col.get(column)
        if r is None:
            return "Too small"
        if not r["significant"]:
            return "No"
        return "Yes: more use wins" if r["direction"] == "Higher" else "Yes: less use wins"

    # Smallest success gap (in points) the S1-vs-S2 success test would usually catch: 80% power at the chosen level
    base = (s1_pos + s2_pos) / (n1 + n2) if n1 + n2 else 0.0
    needed = (100.0 * (norm.ppf(1 - threshold / 2) + norm.ppf(0.8))
              * math.sqrt(base * (1 - base) * (1 / n1 + 1 / n2)) if n1 and n2 and 0 < base < 1 else None)

    def enough_to_see(column):
        """Expected S1-minus-S2 success gap from this tool alone, against the gap the success test can detect."""
        r = corr_by_col.get(column)
        if r is None or needed is None:
            return None, "—"
        high, _ = split_high(combined[column].fillna(0))
        if high is None:
            return None, "—"
        shift = float(high.iloc[:n1].mean() - high.iloc[n1:].mean())  # share of high-use conversations, S1 - S2
        expected = round(shift * (r["high_rate"] - r["low_rate"]), 1) + 0.0   # in success points (no "-0.0")
        verdict = "Yes" if abs(expected) >= needed else "No"
        return expected, f"{verdict}: {expected:+.1f} pts expected, {needed:.1f} needed"

    matrix = []
    for t in thin:                                            # too few uses (or too small a sample) to test
        matrix.append({"behaviour": t["behaviour"], "changed": None, "matters": None, "used": t["used"],
                       "effective": effective(t["column"]), "enough": "—", "expected": None,
                       "differs": "Not enough data", "success_text": success_text,
                       "interpretation": "Too small to analyse", "rank": (6, -t["used"])})
    # sorted by category, then strongest first inside it (smallest p for the use difference)
    for d in diffs:
        changed = d["significant"]
        use_cmp = {"S1 higher": ">", "S2 higher": "<"}.get(d["direction"], "≈") if changed else "≈"
        result_moved = success_cmp != "≈"
        eff = effective(d["column"])
        if changed and result_moved:
            # Only "matters" when the tool itself is linked to success (table 3) and the better sample moved
            # the way that helps: more use for "more use wins", less use for "less use wins".
            if not eff.startswith("Yes"):
                label, rank = "Changed, not linked to success", 2
            elif (use_cmp == success_cmp) == (eff == "Yes: more use wins"):
                label, rank = "Changed and matters", 0
            else:
                label, rank = "Changed, works against", 1
        elif changed:
            label, rank = "Changed but no result impact", 3
        elif result_moved:
            label, rank = "No change but result differed", 4
        else:
            label, rank = "Did not change meaningfully at all", 5
        matrix.append({"behaviour": d["behaviour"], "changed": changed, "matters": changed and result_moved,
                       "use_cmp": use_cmp, "success_cmp": success_cmp, "effective": eff,
                       **dict(zip(("expected", "enough"), enough_to_see(d["column"]))),
                       "differs": ("Yes: S1 " if use_cmp != "≈" else "No: S1 ") + use_cmp + " S2",
                       "success_text": success_text, "interpretation": label, "rank": (rank, d["p"])})
    matrix.sort(key=lambda m: m["rank"])
    diffs.sort(key=lambda r: r["p"])
    corrs.sort(key=lambda r: r["p"])

    sig_beh = [d for d in diffs if d["significant"]]
    outcome_sig = outcome_p is not None and outcome_p < threshold
    better = "S2" if s2_rate > s1_rate else "S1"
    both = [m for m in matrix if m["interpretation"] == "Changed and matters"]
    if not n1 or not n2:
        empty = " and ".join(name for name, n in (("Sample 1", n1), ("Sample 2", n2)) if not n)
        interpretation = f"{empty} has no analysed calls for these filters, so nothing can be compared."
    elif both and outcome_sig:
        interpretation = (f"{better} shows different behaviours and better results: a possible pattern to copy "
                          f"({', '.join(m['behaviour'] for m in both)}).")
    elif sig_beh and outcome_sig:
        interpretation = (f"{better} has better results and its tool use differs, but not in tools linked to "
                          "success, so the tools measured here do not explain the gap.")
    elif sig_beh:
        interpretation = "Behaviours differ between the samples, but the success rates do not: no result impact yet."
    elif outcome_sig:
        interpretation = (f"{better} has better results but no clear differences in tool use: "
                          "more data or other factors may explain it.")
    else:
        interpretation = "No clear differences in tool use or results at this confidence level. More data may be needed."

    key = "lead_id" if "calls" in df1.columns else "call_id"
    overlap = (len(set(df1[key]) & set(df2[key]))
               if n1 and n2 and key in df1.columns and key in df2.columns else 0)
    warnings = _warnings(n1, s1_pos, "Sample 1") + _warnings(n2, s2_pos, "Sample 2")
    if overlap:
        warnings.append(f"{overlap} records are in both samples. The tests assume separate samples, so "
                        "compare one person with the rest of the group, or before with after, not with a "
                        "group that includes them.")
    if label1 != label2:
        warnings.append("The samples use different success definitions, so their success rates and the "
                        "combined links to success are not like for like.")
    return {"n1": n1, "n2": n2, "s1_positive": s1_pos, "s2_positive": s2_pos, "label1": label1,
            "label2": label2, "overlap": overlap,
            "s1_rate": round(s1_rate, 1), "s2_rate": round(s2_rate, 1),
            "outcome_p": outcome_p, "outcome_p_display": fmt_p(outcome_p), "outcome_stars": stars(outcome_p),
            "outcome_confidence": None if outcome_p is None else confidence_pct(outcome_p),
            "diffs": diffs, "corrs": corrs, "matrix": matrix, "needed": needed, "interpretation": interpretation,
            "warnings": warnings}


def _warnings(n, positive, name):
    out = []
    if n < MIN_SAMPLE:
        out.append(f"{name} has only {n} records; results may not be reliable (30 or more recommended).")
    if n and (positive < 5 or n - positive < 5):
        out.append(f"{name} has fewer than 5 records with or without the outcome, "
                   "so chi-squared results are unreliable.")
    return out
