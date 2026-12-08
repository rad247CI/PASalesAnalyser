"""Import a call CSV (or a zip containing it) into the calls table.

Two layouts are accepted:
  - headerless, 24 columns (the first extract): 0 salesperson, 1 start, 2 end, 3 duration (s),
    4 direction, 5 phone, 6 lead ID, 23 transcript;
  - with a header row (later extracts): the same fields found by column name, wherever they are
    (SalesPerson or UserName, CallStarted, CallEnded, CallDurationInSeconds, CallDirection, ExternalPhone,
    TranscriptionText, and LeadEntityID when present). PA's export (UserName, UserID, CallStarted,
    CallEnded, CallDurationInSeconds, CallDirection, ExternalPhone, TranscriptionText) has no lead ID
    and no sale columns; UserID is ignored. "anonymous" numbers have no digits, so they get no phone
    hash and are never joined to other calls.
Sale details are also read where present: HasSale, ValidSale, SaleAfterCall, DateSold, SaleAmount and
SaleCancelled (columns 11, 12, 13, 17, 19 and 20 in the headerless layout). Other columns, such as wrap
codes and industry, are ignored.
"""
import csv
import hashlib
import io
import re
import zipfile
from datetime import datetime

from sqlalchemy import bindparam, select, update

from .db import analyses, calls, classifications, errors
from .localtime import local_date
from .phone import hash_phone

csv.field_size_limit(2**31 - 1)

EXPECTED_COLUMNS = 24
COL = {"salesperson": 0, "start": 1, "end": 2, "duration": 3, "direction": 4,
       "phone": 5, "lead_id": 6, "transcript": 23}
SALE_COL = {"has_sale": 11, "valid_sale": 12, "sale_after_call": 13, "date_sold": 17, "sale_amount": 19,
            "sale_cancelled": 20}
SALE_HEADER_NAMES = {"has_sale": "hassale", "valid_sale": "validsale", "sale_after_call": "saleaftercall",
                     "date_sold": "datesold", "sale_amount": "saleamount", "sale_cancelled": "salecancelled"}
SALE_FIELDS = ("has_sale", "valid_sale", "sale_after_call", "date_sold", "sale_cancelled", "sale_amount_text",
               "sale_amount", "sale_amount_2")
# Each field's accepted header names, in order of preference. PA's export calls the salesperson UserName.
HEADER_NAMES = {"salesperson": ("salesperson", "username"), "start": ("callstarted",), "end": ("callended",),
                "duration": ("calldurationinseconds",), "direction": ("calldirection",),
                "phone": ("externalphone",), "transcript": ("transcriptiontext",)}
# Optional: PA's export has no lead ID, so calls are joined into conversations by phone number alone.
OPTIONAL_HEADER_NAMES = {"lead_id": "leadentityid", **SALE_HEADER_NAMES}


def header_columns(row):
    """Column positions from a header row, or None if the row is not a recognised header."""
    names = [c.strip().lstrip("\ufeff").lower() for c in row]
    found = {}
    for key, options in HEADER_NAMES.items():
        match = next((n for n in options if n in names), None)
        if match is None:
            return None
        found[key] = names.index(match)
    found.update({key: names.index(name) for key, name in OPTIONAL_HEADER_NAMES.items() if name in names})
    return found


def _amounts(value):
    """'$504.16 / $262.16' -> ('$504.16 / $262.16', 504.16, 262.16); missing parts are None."""
    value = _clean(value)
    if value is None:
        return None, None, None
    numbers = [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", value)]
    return value[:80], (numbers[0] if numbers else None), (numbers[1] if len(numbers) > 1 else None)


def _sale_fields(row, col):
    def get(key):
        i = col.get(key)
        return row[i] if i is not None and i < len(row) else None
    text_, first, second = _amounts(get("sale_amount"))
    return {"has_sale": _parse_int(get("has_sale")), "valid_sale": _parse_int(get("valid_sale")),
            "sale_after_call": _parse_int(get("sale_after_call")), "date_sold": _parse_dt(get("date_sold")),
            "sale_cancelled": _parse_int(get("sale_cancelled")), "sale_amount_text": text_,
            "sale_amount": first, "sale_amount_2": second}


class ImportErrorWithReason(Exception):
    pass


def _clean(value):
    value = (value or "").strip()
    return None if value == "" or value.upper() == "NULL" else value


def _parse_dt(value):
    value = _clean(value)
    if value is None:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"unrecognised date {value!r}")


def _parse_int(value):
    value = _clean(value)
    return None if value is None else int(float(value))


def make_call_id(salesperson, start, end, phone):
    key = "|".join(str(x or "") for x in (salesperson, start, end, phone))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def read_text(data: bytes, filename: str) -> str:
    """Return the CSV text from raw upload bytes, unzipping if needed."""
    if filename.lower().endswith(".zip") or data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = [m for m in z.infolist() if m.filename.lower().endswith(".csv") and not m.is_dir()
                       and not m.filename.startswith("__MACOSX/") and not m.filename.split("/")[-1].startswith("._")]
            if not members:
                raise ImportErrorWithReason("The zip file contains no .csv file.")
            data = z.read(members[0])
    return data.decode("utf-8-sig", errors="replace")


def parse_rows(text: str, source_file: str = None):
    """Yield (record dict or None, problem or None) for each CSV row."""
    reader = csv.reader(io.StringIO(text, newline=""))
    col, width = {**COL, **SALE_COL}, EXPECTED_COLUMNS
    for line_no, row in enumerate(reader, start=1):
        if not row or all(not c.strip() for c in row):
            continue
        if line_no == 1 and (found := header_columns(row)):
            col, width = found, len(row)                      # a file with a header row
            continue
        if len(row) != width:
            yield None, f"row {line_no}: expected {width} columns, found {len(row)}"
            continue
        try:
            started = _parse_dt(row[col["start"]])
        except ValueError:
            if line_no == 1:
                continue  # a header row, if one is ever added
            yield None, f"row {line_no}: start time not recognised"
            continue
        try:
            record = {
                "salesperson": _clean(row[col["salesperson"]]),
                "started_at": started,
                "ended_at": _parse_dt(row[col["end"]]),
                "duration_s": _parse_int(row[col["duration"]]),
                "direction": _clean(row[col["direction"]]),
                "phone": None,   # the number itself is not stored; it is still part of the call ID below
                "phone_hash": hash_phone(row[col["phone"]]),
                "lead_id": _clean(row[col["lead_id"]]) if "lead_id" in col else None,
                "transcript": _clean(row[col["transcript"]]),
                **_sale_fields(row, col),
                "source_file": source_file,
            }
        except ValueError as e:
            yield None, f"row {line_no}: {e}"
            continue
        record["call_id"] = make_call_id(row[col["salesperson"]], row[col["start"]],
                                         row[col["end"]], row[col["phone"]])
        yield record, None


def import_csv(engine, text: str, source_file: str = None) -> dict:
    """Insert new calls and refresh the lead ID and sale details on existing ones. Safe to re-run."""
    records, problems, seen = [], [], set()
    for record, problem in parse_rows(text, source_file):
        if problem:
            problems.append(problem)
        elif record["call_id"] not in seen:
            seen.add(record["call_id"])
            records.append(record)

    with engine.begin() as conn:
        existing = set(conn.execute(select(calls.c.call_id)).scalars())
        new = [r for r in records if r["call_id"] not in existing]
        old = [r for r in records if r["call_id"] in existing]
        for i in range(0, len(new), 500):
            conn.execute(calls.insert(), new[i:i + 500])
        if old:
            stmt = (update(calls).where(calls.c.call_id == bindparam("b_call_id"))
                    .values(lead_id=bindparam("b_lead_id"), phone_hash=bindparam("b_phone_hash"),
                            **{f: bindparam("b_" + f) for f in SALE_FIELDS}))
            conn.execute(stmt, [{"b_call_id": r["call_id"], "b_lead_id": r["lead_id"], "b_phone_hash": r["phone_hash"],
                                 **{"b_" + f: r[f] for f in SALE_FIELDS}} for r in old])
        merged = assign_conversations(conn)
        from .sequence import correct_committed     # new CRM data can confirm or contradict AI sales
        correct_committed(conn)
    return {"inserted": len(new), "updated": len(old), "skipped": len(problems), "problems": problems[:20],
            "merged": merged}


def conversation_groups(rows):
    """Which calls form one conversation. rows: (call_id, lead_id, phone_hash, started_at).

    Calls on the same local calendar day are one conversation when they share a lead ID, or, when one
    or both of them has no lead ID, when they share a phone number (its keyed hash). Calls with two
    different lead IDs are never joined. A call with no lead ID whose number was used that day for
    calls on more than one lead is left on its own rather than guessed.
    Returns call_id -> conversation_id (the call_id of the conversation's first call).
    """
    days = {}
    for r in rows:
        days.setdefault(local_date(r[3]) if r[3] else None, []).append(r)
    target = {}
    for day, day_rows in days.items():
        day_rows = sorted(day_rows, key=lambda r: (r[3] is None, r[3] or 0, r[0]))
        if day is None:
            target.update({r[0]: r[0] for r in day_rows})
            continue
        group = {}                         # call_id -> group key
        leads_by_phone = {}
        for call_id, lead, phone, _ in day_rows:
            if lead is not None:
                group[call_id] = ("lead", lead)
                if phone:
                    leads_by_phone.setdefault(phone, set()).add(lead)
        for call_id, lead, phone, _ in day_rows:
            if lead is not None:
                continue
            leads = leads_by_phone.get(phone, set()) if phone else set()
            if not phone or len(leads) > 1:
                group[call_id] = ("call", call_id)
            elif leads:
                group[call_id] = ("lead", next(iter(leads)))
            else:
                group[call_id] = ("phone", phone)
        first = {}
        for call_id, *_ in day_rows:       # time order, so the first call seen leads the conversation
            target[call_id] = first.setdefault(group[call_id], call_id)
    return target


def assign_conversations(conn):
    """Group calls into conversations (see conversation_groups) and store conversation_id.

    Returns how many calls were joined onto an earlier call. A conversation that gains or loses calls
    after its first call was analysed keeps its results, but they covered only part of the conversation:
    each such case is logged on the Analyse page's errors list so it can be re-run.
    """
    rows = conn.execute(select(calls.c.call_id, calls.c.lead_id, calls.c.phone_hash, calls.c.started_at,
                               calls.c.conversation_id)).all()
    target = conversation_groups([(r.call_id, r.lead_id, r.phone_hash, r.started_at) for r in rows])
    before = {}
    for r in rows:
        before.setdefault(r.conversation_id or r.call_id, set()).add(r.call_id)
    after = {}
    for call_id, conv in target.items():
        after.setdefault(conv, set()).add(call_id)
    updates = [{"b_call_id": r.call_id, "b_conv": target[r.call_id]}
               for r in rows if r.conversation_id != target[r.call_id]]
    if updates:
        conn.execute(update(calls).where(calls.c.call_id == bindparam("b_call_id"))
                     .values(conversation_id=bindparam("b_conv")), updates)
        changed = [conv for conv, members in after.items() if before.get(conv, {conv}) != members]
        analysed = set()
        for table in (analyses, classifications):
            for i in range(0, len(changed), 500):
                analysed.update(conn.execute(select(table.c.call_id).where(
                    table.c.call_id.in_(changed[i:i + 500]))).scalars())
        for conv in sorted(analysed):
            conn.execute(errors.insert().values(
                call_id=conv, step="conversation",
                message=f"This conversation now has {len(after[conv])} calls but was analysed with a different "
                        f"set; re-run it with [overwrite] to cover the whole conversation."))
    return sum(len(m) - 1 for m in after.values())
