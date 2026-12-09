import io
import re
import zipfile
from datetime import datetime

from sqlalchemy import func, select

from app.analysis import load_prompts, pending_call_ids, process_call
from app.db import analyses, calls, classifications
from app.importer import import_csv, read_text
from app import stats as st
from conftest import FakeClient, csrf_from, csv_text, make_row


def test_html_is_not_cached_and_stylesheet_url_is_versioned(client, app):
    response = client.get("/login")
    html = response.get_data(as_text=True)
    version = app.config["STATIC_ASSET_VERSION"]

    assert "no-store" in response.headers["Cache-Control"]
    assert f"/static/style.css?v={version}" in html

    stylesheet = client.get(f"/static/style.css?v={version}")
    assert stylesheet.status_code == 200
    assert stylesheet.headers["Cache-Control"].startswith("no-cache")


def test_import_is_repeatable_and_refreshes_lead_details(app):
    rows = [make_row(1), make_row(2), ["too", "short"]]
    first = import_csv(app.engine, csv_text(rows))
    assert (first["inserted"], first["updated"], first["skipped"]) == (2, 0, 1)
    rows[1][6] = "2002"
    second = import_csv(app.engine, csv_text(rows))
    assert (second["inserted"], second["updated"]) == (0, 2)
    with app.engine.connect() as conn:
        assert sorted(conn.execute(select(calls.c.lead_id)).scalars()) == ["1001", "2002"]
        assert "lead_signed" not in calls.c  # column 13 is not imported


def test_phone_numbers_are_kept_only_as_a_keyed_hash(app, monkeypatch):
    from app.db import upgrade_schema
    from app.phone import hash_phone
    monkeypatch.setenv("PHONE_HASH_KEY", "test-key")
    a, b, c = make_row(1), make_row(1), make_row(2)
    a[5], b[5], c[5] = "0400 000 001", "0400000002", "+61400000001"   # c is a's number, written differently
    assert import_csv(app.engine, csv_text([a, b, c]))["inserted"] == 3
    with app.engine.connect() as conn:
        rows = conn.execute(select(calls.c.phone, calls.c.phone_hash).order_by(calls.c.started_at)).all()
    assert all(phone is None for phone, _ in rows)                     # the number itself is never stored
    hashes = [h for _, h in rows]
    assert len(hashes[0]) == 64 and "0400" not in hashes[0]
    assert len(set(hashes)) == 2 and hashes[0] == hash_phone("0400000001")   # same number links up
    monkeypatch.setenv("PHONE_HASH_KEY", "another-key")
    assert hash_phone("0400000001") != hashes[0]                       # without the key it cannot be matched
    monkeypatch.setenv("PHONE_HASH_KEY", "test-key")
    with app.engine.begin() as conn:                                   # a number left by an older version
        conn.execute(calls.update().values(phone="0400000009", phone_hash=None))
    upgrade_schema(app.engine)                                         # runs on every start
    with app.engine.connect() as conn:
        rows = conn.execute(select(calls.c.phone, calls.c.phone_hash)).all()
    assert rows and all(p is None and h == hash_phone("0400000009") for p, h in rows)


def test_null_values_and_zip_upload(app):
    row = make_row(3, lead_id="NULL")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("calls.csv", "﻿" + csv_text([row]))
    import_csv(app.engine, read_text(buf.getvalue(), "calls.zip"))
    with app.engine.connect() as conn:
        r = conn.execute(select(calls)).mappings().first()
    assert r["lead_id"] is None and r["duration_s"] == 300


def test_pipeline_runs_each_step_once_and_skips_not_relevant(app):
    import_csv(app.engine, csv_text([make_row(1), make_row(2, lead_id="1002")]))
    prompts, fake = load_prompts(), FakeClient()
    ids = pending_call_ids(app.engine, prompts, fake.model)
    assert len(ids) == 2
    assert process_call(app.engine, fake, prompts, ids[0]) == "Follow Up"  # FakeClient default
    assert fake.calls == 2  # classify + analyse
    process_call(app.engine, fake, prompts, ids[0])
    assert fake.calls == 2  # nothing re-run
    nr = FakeClient(outcome="Not Relevant")
    assert process_call(app.engine, nr, prompts, ids[1]) == "Not Relevant"
    assert nr.calls == 1
    assert pending_call_ids(app.engine, prompts, fake.model) == []
    with app.engine.connect() as conn:
        a = conn.execute(select(analyses)).mappings().first()
        assert a["hunting"] == 2 and a["echo_count"] == 0 and a["pull_questions"] == 4
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 2


def test_dataset_outcomes_by_call_and_by_lead(app):
    rows = [make_row(1, lead_id="A"), make_row(2, lead_id="A"), make_row(3, lead_id="B"),
            make_row(4, lead_id="B"), make_row(5, lead_id="C")]
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    with app.engine.connect() as conn:
        ids = {r.started_at.day: r.call_id for r in conn.execute(select(calls.c.call_id, calls.c.started_at))}
    outcomes = {1: "Committed", 2: "No Commitment", 3: "Buy In", 4: "Follow Up", 5: "Not Relevant"}
    for day, outcome in outcomes.items():
        process_call(app.engine, FakeClient(outcome=outcome), prompts, ids[day])

    def coded(success, compare=None):
        df = st.build_dataset(app.engine, success=success, compare=compare)
        return {day: int(df.loc[df["call_id"] == ids[day], "outcome"].iloc[0]) for day in (1, 2, 3, 4)
                if (df["call_id"] == ids[day]).any()}

    assert len(st.build_dataset(app.engine)) == 4  # the Not Relevant call is left out
    # 1 Committed, 2 No Commitment, 3 Buy In, 4 Follow Up
    assert coded(["Committed"]) == {1: 1, 2: 0, 3: 0, 4: 0}                       # Committed vs everything else
    assert coded(["Committed"], ["Buy In"]) == {1: 1, 3: 0}                        # Committed vs Buy In only
    assert coded(["Committed", "Buy In"]) == {1: 1, 2: 0, 3: 1, 4: 0}              # either vs everything else
    assert coded(["Committed", "Buy In"], ["Follow Up"]) == {1: 1, 3: 1, 4: 0}     # either vs Follow Up only
    by_lead = st.build_dataset(app.engine, unit="lead").set_index("lead_id")
    assert by_lead.loc["A", "outcome"] == 1 and by_lead.loc["A", "calls"] == 2
    assert by_lead.loc["B", "outcome"] == 0 and by_lead.loc["B", "calls"] == 2
    assert "C" not in by_lead.index
    assert by_lead.loc["A", "anchor_setter"] == 1.0  # "Salesperson" -> 1


def test_conversation_groups_by_lead_or_by_phone_when_a_lead_is_missing():
    from app.importer import conversation_groups
    d = lambda h: datetime(2026, 5, 4, h)          # UTC; 4 May 10:00-20:00 Sydney
    rows = [("a", "L1", "p1", d(0)), ("b", "L1", "p9", d(1)),       # same lead, different numbers: joined
            ("c", None, "p1", d(2)),                                # no lead, L1's number: joins L1
            ("e", None, "p2", d(3)), ("f", None, "p2", d(4)),       # no lead, same number: joined
            ("g", "L2", "p3", d(5)), ("h", "L3", "p3", d(6)),       # two leads, one number: never joined
            ("i", None, "p3", d(7)),                                # number used for two leads: left alone
            ("j", None, "p2", datetime(2026, 5, 5, 3)),             # next local day: new conversation
            ("k", None, None, d(8)), ("m", None, None, d(9))]       # no number, no lead: alone
    t = conversation_groups(rows)
    assert t["b"] == t["c"] == "a" and t["f"] == "e"
    assert t["g"] == "g" and t["h"] == "h" and t["i"] == "i" and t["j"] == "j"
    assert t["k"] == "k" and t["m"] == "m"


def test_relinking_flags_analysed_conversations_that_change(app):
    from app.db import errors
    from app.importer import assign_conversations
    import_csv(app.engine, csv_text([make_row(1, lead_id="NULL"), make_row(2, lead_id="NULL")]))
    prompts = load_prompts()
    first = sorted(pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False))
    for cid in first:
        process_call(app.engine, FakeClient(), prompts, cid, review=True, analyse=False)
    with app.engine.begin() as conn:                # move the second call onto the first one's day
        conn.execute(calls.update().where(calls.c.started_at == datetime(2026, 5, 2, 1)).values(
            started_at=datetime(2026, 5, 1, 2)))
        assert assign_conversations(conn) == 1
        flagged = conn.execute(select(errors.c.step)).scalars().all()
    assert flagged == ["conversation"]


def test_calls_to_a_lead_on_the_same_local_day_become_one_conversation(app):
    # Stored times are UTC; Sydney is UTC+10 in May.
    def row(start, end, lead, text):
        r = make_row(1, lead_id=lead, transcript=text)
        r[1], r[2] = f"{start}:00.000", f"{end}:00.000"
        fmt = "%Y-%m-%d %H:%M"
        r[3] = str(int((datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds()))
        return r
    rows = [row("2026-05-01 23:00", "2026-05-01 23:30", "L1", "internal: Part one?  external: Yes."),      # 2 May 09:00
            row("2026-05-02 01:00", "2026-05-02 01:08", "L1", "internal: Part two?  external: Signed."),   # 2 May 11:00
            row("2026-05-02 03:00", "2026-05-02 03:05", "L1", "internal: Part three?  external: Done."),   # 2 May 13:00
            row("2026-05-02 23:00", "2026-05-02 23:05", "L1", "internal: Next day?  external: No."),       # 3 May 09:00
            row("2026-05-01 01:00", "2026-05-01 01:05", "L3", "internal: Morning?  external: Hi."),        # 1 May 11:00
            row("2026-05-01 22:30", "2026-05-01 22:35", "L3", "internal: Next morning?  external: Hi."),   # 2 May 08:30
            row("2026-05-01 23:10", "2026-05-01 23:12", "L2", "internal: Other lead?  external: Hi."),
            row("2026-05-01 23:20", "2026-05-01 23:21", "NULL", "internal: No lead?  external: Hi."),
            row("2026-05-01 23:25", "2026-05-01 23:26", "NULL", "internal: No lead again?  external: Hi.")]
    result = import_csv(app.engine, csv_text(rows))
    assert result["merged"] == 2  # only L1's 2 May calls join; L3's calls share a UTC date but not a local one
    prompts = load_prompts()
    assert len(pending_call_ids(app.engine, prompts, "fake-model")) == 7
    with app.engine.connect() as conn:
        first = conn.execute(select(calls.c.call_id)
                             .where(calls.c.started_at == datetime(2026, 5, 1, 23, 0))).scalar()
    from app.analysis import conversation_transcript
    text = conversation_transcript(app.engine, first)
    assert text.index("Part one?") < text.index("Part two?") < text.index("Part three?")
    assert "Next day?" not in text
    process_call(app.engine, FakeClient(outcome="Committed"), prompts, first)
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 1
    df = st.build_dataset(app.engine, min_duration=40 * 60)  # 30 + 8 + 5 minutes combined passes 40
    assert list(df["call_id"]) == [first]


def test_samples_by_salesperson_and_overlap_warning(app):
    rows = []
    for day, person, lead in ((1, "amy", "A1"), (2, "amy", "A2"), (3, "ben", "B1"), (4, "cat", "C1"), (5, "ben", "B2")):
        r = make_row(day, lead_id=lead)
        r[0] = person
        rows.append(r)
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model"):
        process_call(app.engine, FakeClient(outcome="Committed"), prompts, cid)
    amy = st.build_dataset(app.engine, people=["amy"])
    rest = st.build_dataset(app.engine, people=["amy"], exclude_people=True)
    everyone = st.build_dataset(app.engine)
    assert sorted(amy["salesperson"]) == ["amy", "amy"]
    assert sorted(rest["salesperson"]) == ["ben", "ben", "cat"]
    assert len(everyone) == 5
    assert not any("in both samples" in w for w in st.run_comparison(amy, rest)["warnings"])
    assert any("2 records are in both samples" in w for w in st.run_comparison(amy, everyone)["warnings"])
    labels = st.run_comparison(amy, rest, "Committed vs Buy In", "Committed vs Follow Up")["warnings"]
    assert any("different success definitions" in w for w in labels)


def test_per_10_minutes_divides_counts_by_conversation_length(app, logged_in):
    import_csv(app.engine, csv_text([make_row(1, duration="300")]))  # 5-minute call
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model"):
        process_call(app.engine, FakeClient(outcome="Committed", hunting=2), prompts, cid)
    totals = st.build_dataset(app.engine)
    rates = st.build_dataset(app.engine, per_10_minutes=True)
    assert totals["hunting"].iloc[0] == 2 and rates["hunting"].iloc[0] == 4.0       # 2 in 5 min = 4 per 10 min
    assert rates["anchor_setter"].iloc[0] == totals["anchor_setter"].iloc[0] == 1.0  # yes/no tools unchanged
    export = logged_in.get("/calls/export.csv").get_data(as_text=True).splitlines()
    header, row = export[0].split(","), export[1].split(",")
    assert row[header.index("Hunting questions per 10 min")] == "4.0"
    page = logged_in.get("/stats?success=ai&mode=behaviours&rate=per10&s1_success=Committed&s1_compare=Buy+In")
    assert "uses per 10 minutes of call" in page.get_data(as_text=True)


def test_tool_filter_keeps_matching_conversations(app, logged_in):
    import_csv(app.engine, csv_text([make_row(d, lead_id=f"L{d}") for d in (1, 2, 3)]))
    prompts = load_prompts()
    with app.engine.connect() as conn:
        ids = {r.started_at.day: r.call_id for r in conn.execute(select(calls.c.call_id, calls.c.started_at))}
    for day, hunting in ((1, 0), (2, 2), (3, 4)):
        process_call(app.engine, FakeClient(outcome="Committed", hunting=hunting), prompts, ids[day])
    def days(op, value):
        df = st.build_dataset(app.engine, tool_filter=("hunting", op, value))
        return sorted(day for day, cid in ids.items() if cid in set(df["call_id"]))
    assert days("ge", 1) == [2, 3]
    assert days("le", 2) == [1, 2]
    assert days("eq", 4) == [3]
    assert len(st.build_dataset(app.engine, tool_filter=("anchor_setter", "ge", 1))) == 3  # non-count: ignored
    page = logged_in.get("/stats?success=ai&mode=regression&s1_filter_tool=hunting&s1_filter_op=ge&s1_filter_value=1"
                         "&s1_success=Committed&s1_compare=Buy+In").get_data(as_text=True)
    assert "Hunting questions at least 1" in page


def test_regression_page_draws_a_chart_per_tool(app, logged_in):
    rows = []
    for i in range(30):
        r = make_row(1, lead_id=f"L{i}")
        r[1], r[2] = f"2026-05-01 01:{i:02d}:00.000", f"2026-05-01 01:{i:02d}:30.000"
        rows.append(r)
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    for n, cid in enumerate(sorted(pending_call_ids(app.engine, prompts, "fake-model"))):
        outcome = "Committed" if n % 3 == 0 else "No Commitment"
        process_call(app.engine, FakeClient(outcome=outcome, hunting=n % 4), prompts, cid)
    page = logged_in.get("/stats?success=ai&mode=regression&rate=total&s1_success=Committed&s1_compare=No+Commitment")
    html = page.get_data(as_text=True)
    assert html.count('<figure class="uses-chart"') >= 1
    assert 'class="bar"' in html and 'class="pred"' in html and 'class="overall"' in html
    assert 'Hunting questions' in html


def test_old_pull_statements_column_is_renamed_keeping_data(tmp_path):
    import sqlite3
    from sqlalchemy import inspect as sa_inspect
    from app.db import make_engine
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE analyses (id INTEGER PRIMARY KEY, call_id TEXT, prompt_version TEXT, "
                "model TEXT, pull_questions INTEGER, pull_statements INTEGER)")
    con.execute("INSERT INTO analyses (call_id, prompt_version, model, pull_questions, pull_statements) "
                "VALUES ('c1', 'v', 'm', 7, 93)")
    con.commit()
    con.close()
    for _ in range(2):                                   # safe to run on every start
        engine = make_engine(f"sqlite:///{path}")
        columns = {c["name"] for c in sa_inspect(engine).get_columns("analyses")}
        assert "push_statements" in columns and "pull_statements" not in columns
        with engine.connect() as conn:
            assert conn.exec_driver_sql("SELECT pull_questions, push_statements FROM analyses").first() == (7, 93)
        engine.dispose()


def test_question_share_in_dataset_and_export(app, logged_in):
    text = ("external: Hi.  internal: Hello there. How are you today? What made you come to us? "
            "We collect debts for businesses. Our team works on commission.")
    import_csv(app.engine, csv_text([make_row(1, transcript=text)]))
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model"):
        process_call(app.engine, FakeClient(outcome="Committed"), prompts, cid)
    df = st.build_dataset(app.engine)
    # 2 questions, 3 statements ("Hello there." "We collect debts..." "Our team works...")
    assert (df["pull_questions"].iloc[0], df["push_statements"].iloc[0]) == (2, 3)
    assert df["question_share"].iloc[0] == 40.0
    export = logged_in.get("/calls/export.csv").get_data(as_text=True).splitlines()
    header, row = export[0].split(","), export[1].split(",")
    assert "Push statements" in header and "Pull statements" not in header
    assert row[header.index("Question share %")] == "40.0"


def test_trend_line_options_render(app, logged_in):
    rows = []
    for i in range(30):
        r = make_row(1, lead_id=f"L{i}")
        r[1], r[2] = f"2026-05-01 01:{i:02d}:00.000", f"2026-05-01 01:{i:02d}:30.000"
        rows.append(r)
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    for n, cid in enumerate(sorted(pending_call_ids(app.engine, prompts, "fake-model"))):
        process_call(app.engine, FakeClient(outcome="Committed" if n % 3 == 0 else "No Commitment", hunting=n % 5),
                     prompts, cid)
    base = "/stats?success=ai&mode=regression&rate=total&s1_success=Committed&s1_compare=No+Commitment&trend="
    for trend in ("used", "straight", "sweet", "sour", "step"):
        html = logged_in.get(base + trend).get_data(as_text=True)
        # every graph has its own trend menu (Used first), always starting straight
        assert html.count('class="trend-pick"') == html.count('<figure class="uses-chart"')
        assert html.count('data-view="used"') == html.count('<figure class="uses-chart"')
        assert '<option value="straight" selected>' in html and 'name="trend"' not in html, trend
        assert trend == "straight" or f'<option value="{trend}" selected>' not in html, trend
    html = logged_in.get(base + "step").get_data(as_text=True)
    assert 'class="elbow-pick"' in html and 'data-line="straight"' in html and 'data-line="step-' in html
    assert "elbow after" in html and "function applyTrend" in html
    assert 'name="elbow_col"' not in html                                     # the page-wide elbow setting is gone


def test_outcome_groups_are_validated():
    assert st.clean_outcomes(["Committed"], ["Committed", "Buy In"]) == (["Committed"], ["Buy In"], None)
    assert st.clean_outcomes([], ["Buy In"])[2] == "Choose at least one outcome that counts as success."
    assert st.clean_outcomes(["Committed"], ["Committed"])[2] == "Choose at least one different outcome to compare with."
    assert st.describe_outcome(["Committed", "Buy In"], ["Follow Up"]) == "Committed or Buy In vs Follow Up"


def test_dates_are_local_sydney_days():
    from datetime import date
    from app.localtime import local_date, local_midnight_utc
    assert local_midnight_utc(date(2026, 5, 2)) == datetime(2026, 5, 1, 14, 0)    # AEST, UTC+10
    assert local_midnight_utc(date(2026, 1, 15)) == datetime(2026, 1, 14, 13, 0)  # AEDT, UTC+11
    assert local_date(datetime(2026, 4, 1, 23, 59)) == date(2026, 4, 2)


def test_login_required_and_bad_password(client):
    assert client.get("/").status_code == 302
    token = csrf_from(client.get("/login").get_data(as_text=True))
    resp = client.post("/login", data={"email": "admin@example.com", "password": "wrong", "csrf_token": token})
    assert "incorrect" in resp.get_data(as_text=True)


def test_post_without_csrf_is_rejected(logged_in):
    assert logged_in.post("/admin/users/add", data={"email": "x@y.com", "password": "abcdefghijk"}).status_code == 400


def test_pages_render_with_data(app, logged_in):
    import_csv(app.engine, csv_text([make_row(1), make_row(2)]))
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model"):
        process_call(app.engine, FakeClient(), prompts, cid)
    home = logged_in.get("/calls").get_data(as_text=True)
    assert "calls imported" in home and "Import calls" in home
    assert logged_in.get("/").headers["Location"].endswith("/calls")
    page = logged_in.get("/calls").get_data(as_text=True)
    assert "Follow Up" in page
    call_id = re.search(r'href="/calls/([0-9a-f]{16})"', page).group(1)
    detail = logged_in.get(f"/calls/{call_id}").get_data(as_text=True)
    assert "What made you come to us?" in detail and "Hunting questions" in detail
    export = logged_in.get("/calls/export.csv")
    assert export.mimetype == "text/csv" and "Hunting questions" in export.get_data(as_text=True)
    both = "&s1_success=Committed&s1_success=Buy+In&s1_compare=Follow+Up&s1_compare=No+Commitment" \
           "&s2_success=Committed&s2_success=Buy+In&s2_compare=Follow+Up&s2_compare=No+Commitment"
    for url, heading in (
            ("/stats?success=ai&mode=behaviours&unit=call" + both, "<h2>Which tools are linked to success</h2>"),
            ("/stats?success=ai&mode=compare&unit=lead&s1_end=2026-05-01&s2_start=2026-05-02" + both, "<h2>Samples</h2>"),
            ("/stats?success=ai&mode=tools&s1_people=sam.s&s2_people=sam.s&s2_people_mode=exclude" + both, "Tool use: Sample 1 vs Sample 2"),
            # before and after: Sample 2 takes the people from Sample 1 and keeps its own dates
            ("/stats?success=ai&mode=before_after&s1_people=sam.s&s1_end=2026-05-01&s2_people=zed&s2_start=2026-05-02"
             "&s1_success=Committed&s1_compare=Follow+Up",
             "<td><b>After</b></td><td>sam.s · 2026-05-02 to latest</td>"),
            # cohorts: Sample 2 keeps its own people and takes the dates from Sample 1
            ("/stats?success=ai&mode=cohorts&s1_people=sam.s&s1_end=2026-05-01&s2_people=sam.s&s2_people_mode=exclude"
             "&s2_start=2030-01-01&s1_success=Committed&s1_compare=Follow+Up",
             "<td><b>Cohort 2</b></td><td>Everyone except sam.s · start to 2026-05-01</td>"),
            ("/stats", "Predict tool use effectiveness"),
            ("/stats", "Committed vs everything else"),
            ("/stats?success=ai&mode=behaviours&threshold=0.05" + both, 'value="0.05" selected'),
            ("/stats?success=ai&mode=regression&control_length=1" + both, "How each extra use changes the chance of success")):
        resp = logged_in.get(url)
        assert resp.status_code == 200 and heading in resp.get_data(as_text=True), url
    resp = logged_in.get("/stats?success=ai&mode=behaviours&s1_success=Committed&s1_compare=Committed")
    assert "Choose at least one different outcome" in resp.get_data(as_text=True)
    assert logged_in.get("/admin").status_code == 200


def test_upload_through_the_page(logged_in):
    token = csrf_from(logged_in.get("/calls").get_data(as_text=True))
    data = {"csrf_token": token, "file": (io.BytesIO(csv_text([make_row(1)]).encode()), "calls.csv")}
    resp = logged_in.post("/import", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert "1 new calls" in resp.get_data(as_text=True)


HEADER = ("SalesPerson,WrapCodeID,WrapCodeName,CallStarted,CallEnded,CallDurationInSeconds,CallDirection,"
          "ExternalPhone,LeadEntityID,IndustryName,MatchedOn,MatchingLeadCount,MatchStatus,HasSale,ValidSale,"
          "SaleAfterCall,SaleCount,ValidSaleCount,FirstSaleDate,DateSold,SoldBy,SaleAmount,SaleCancelled,"
          "DaysFromCallToSale,HoursFromCallToSale,TranscriptionText")


def headed_row(row24, wrap=("NULL", "NULL")):
    """The same call laid out like the later extracts: wrap codes after the salesperson."""
    return [row24[0], *wrap, *row24[1:]]


def test_import_with_header_row_matches_headerless_import(app):
    import csv as _csv
    import io as _io
    import zipfile as _zip
    old_rows = [make_row(1, lead_id="L1"), make_row(2, lead_id="L2")]
    import_csv(app.engine, csv_text(old_rows))                                     # first extract layout
    out = _io.StringIO()
    w = _csv.writer(out)
    w.writerow(HEADER.split(","))
    for r in old_rows + [make_row(3, lead_id="L3")]:
        w.writerow(headed_row(r, ("44", "Qualified")))
    buf = _io.BytesIO()
    with _zip.ZipFile(buf, "w") as z:                                               # a Mac zip, with its ._ file
        z.writestr("__MACOSX/._calls.csv", b"\x00\x05junk")
        z.writestr("calls.csv", "\ufeff" + out.getvalue())
    result = import_csv(app.engine, read_text(buf.getvalue(), "calls.csv.zip"))
    assert result["inserted"] == 1 and result["updated"] == 2 and result["skipped"] == 0   # same calls recognised
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(calls)).scalar() == 3
        row = conn.execute(select(calls).where(calls.c.lead_id == "L3")).mappings().one()
        assert row["salesperson"] == "sam.s" and row["direction"] == "outbound" and row["transcript"]


def test_sale_columns_are_imported_from_both_layouts(app):
    # headerless layout: SaleAfterCall is column 13, SaleAmount 19
    r = make_row(1, lead_id="L1")
    r[11], r[12], r[13], r[17], r[19], r[20] = "1", "1", "1", "2026-05-03 00:00:00.000", "$504.16 / $262.16", "0"
    r2 = make_row(2, lead_id="L2")
    r2[13] = "NULL"                               # not matched to a lead: no sale data
    import_csv(app.engine, csv_text([r, r2]))
    with app.engine.connect() as conn:
        row = conn.execute(select(calls).where(calls.c.lead_id == "L1")).mappings().one()
        assert (row["sale_after_call"], row["sale_amount"], row["sale_amount_2"]) == (1, 504.16, 262.16)
        assert row["sale_amount_text"] == "$504.16 / $262.16" and row["sale_cancelled"] == 0
        assert conn.execute(select(calls.c.sale_after_call).where(calls.c.lead_id == "L2")).scalar() is None
    # header layout: re-importing the same call refreshes its sale details
    import csv as _csv
    import io as _io
    out = _io.StringIO()
    w = _csv.writer(out)
    w.writerow(HEADER.split(","))
    h = headed_row(make_row(2, lead_id="L2"))
    names = HEADER.split(",")
    h[names.index("SaleAfterCall")], h[names.index("SaleAmount")] = "1", "$1,200.00 / $300.00"
    import_csv(app.engine, out.getvalue() + _csv_line(h))
    with app.engine.connect() as conn:
        row = conn.execute(select(calls).where(calls.c.lead_id == "L2")).mappings().one()
        assert (row["sale_after_call"], row["sale_amount"], row["sale_amount_2"]) == (1, 1200.0, 300.0)


def _csv_line(row):
    import csv as _csv
    import io as _io
    out = _io.StringIO()
    _csv.writer(out).writerow(row)
    return out.getvalue()


def test_crm_success_counts_sales_on_the_call_and_after_it(app):
    rows = []
    for day, (has, after) in enumerate([("1", "1"), ("1", "0"), ("0", "0"), ("0", "0")], start=1):
        r = make_row(day, lead_id=f"L{day}")
        r[11], r[13] = has, after               # HasSale, SaleAfterCall
        rows.append(r)
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model", review=False):
        process_call(app.engine, FakeClient(), prompts, cid, review=False)
    df = st.build_dataset(app.engine, success_source="sale").sort_values("started_at")
    assert df["outcome"].tolist() == [1, 1, 0, 0]          # sold after the call, sold on the call, no sale


def test_ai_review_can_be_skipped_and_sales_drive_the_stats(app, logged_in):
    rows = []
    for day in range(1, 8):
        r = make_row(day, lead_id=f"L{day}")
        r[13] = "1" if day % 2 else "0"            # sold on odd days
        r[20] = "1" if day == 7 else "0"           # the day-7 sale was later cancelled: still a sale
        rows.append(r)
    no_lead = make_row(8, lead_id="NULL")
    no_lead[13] = "NULL"                          # no lead: no sale data
    rows.append(no_lead)
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model", review=False)
    assert len(ids) == 8
    fake = FakeClient(outcome="Committed", hunting=2)
    for cid in ids:
        assert process_call(app.engine, fake, prompts, cid, review=False) == "Analysed"
    assert fake.calls == 8                                                          # analysis only, no review
    assert pending_call_ids(app.engine, prompts, "fake-model", review=False) == []
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 0
    df = st.build_dataset(app.engine, success_source="sale")
    assert len(df) == 7 and df["outcome"].sum() == 4              # the no-lead call is left out; cancelled still counts
    assert st.build_dataset(app.engine).empty                                        # AI outcome needs the review
    page = logged_in.get("/stats?mode=behaviours").get_data(as_text=True)            # the AI review is the default
    assert 'name="success" value="ai" checked' in page and 'name="success" value="sale" >' in page
    assert "no CRM sale data imported yet" not in page                               # this data has CRM fields
    page = logged_in.get("/stats?mode=behaviours&success=sale").get_data(as_text=True)
    assert "Sale on or after call vs no sale (CRM)" in page
    assert '<div class="ai-outcomes" hidden>' in page and '<p class="crm-outcomes" >' in page   # boxes hidden
    assert 'name="success" value="sale" checked' in page and 'name="success" value="ai" >' in page   # CRM record
    page = logged_in.get("/stats?mode=behaviours&success=ai").get_data(as_text=True)
    assert 'name="success" value="ai" checked' in page and '<select name="success">' not in page
    assert '<div class="ai-outcomes" >' in page and '<p class="crm-outcomes" hidden>' in page
    home = logged_in.get("/analyse").get_data(as_text=True)
    for value in ("success_review", "tool_update", "tool_overwrite"):
        assert f'name="action" value="{value}"' in home


def test_analyse_buttons_choose_steps_and_overwrite(app, logged_in, monkeypatch):
    from app import routes
    seen = []
    monkeypatch.setattr(routes.runner, "start", lambda engine, **kw: (seen.append(kw), (True, "Started."))[1])
    token = csrf_from(logged_in.get("/analyse").get_data(as_text=True))
    for action in ("success_review", "tool_update", "tool_overwrite"):
        logged_in.post("/analysis/start", data={"csrf_token": token, "action": action, "min_duration": "120",
                                                "limit": "5", "start": "2026-05-01", "end": "2026-05-31"})
    assert [(k["review"], k["analyse"], k["overwrite"]) for k in seen] == [
        (True, False, False), (False, True, False), (False, True, True)]
    assert all(k["min_duration"] == 120 and k["limit"] == 5 and k["start"] and k["end"] for k in seen)


def test_review_only_classifies_and_leaves_analyses_alone(app, logged_in):
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1"), make_row(2, lead_id="L2")]))
    prompts = load_prompts()
    first, second = pending_call_ids(app.engine, prompts, "fake-model", review=False)
    process_call(app.engine, FakeClient(hunting=3), prompts, first, review=False)        # analysed earlier
    ids = pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False)
    assert sorted(ids) == sorted([first, second])                     # neither has a review yet
    fake = FakeClient(outcome="Not Relevant")
    for cid in ids:
        assert process_call(app.engine, fake, prompts, cid, review=True, analyse=False) == "Not Relevant"
    assert fake.calls == 2                                            # one review each, no analysis
    assert pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False) == []
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 2
        assert conn.execute(select(analyses.c.hunting)).scalars().all() == [3]   # earlier analysis kept
    # overwrite + review only re-runs every review and still keeps the analysis
    assert sorted(pending_call_ids(app.engine, prompts, "fake-model", overwrite=True, review=True,
                                   analyse=False)) == sorted([first, second])
    process_call(app.engine, FakeClient(outcome="Not Relevant"), prompts, first, overwrite=True, review=True,
                 analyse=False)
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(analyses)).scalar() == 1


def test_ai_review_records_purpose_with_the_outcome(app, logged_in):
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1"), make_row(2, lead_id="L2")]))
    prompts = load_prompts()
    first, second = pending_call_ids(app.engine, prompts, "fake-model", review=False)
    fake = FakeClient(outcome="Committed", purpose="Sales Follow Up")
    assert process_call(app.engine, fake, prompts, first, review=True, analyse=False) == "Committed"
    process_call(app.engine, FakeClient(purpose="Win Back"), prompts, second, review=True, analyse=False)
    assert fake.calls == 1                                  # one AI call gives both outcome and purpose
    with app.engine.connect() as conn:
        row = conn.execute(select(classifications).where(classifications.c.call_id == first)).mappings().one()
    assert (row["outcome"], row["purpose"], row["purpose_confidence"]) == ("Committed", "Sales Follow Up", "Medium")
    assert row["purpose_evidence"] == "as we discussed"
    page = logged_in.get("/calls?purpose=Sales+Follow+Up").get_data(as_text=True)
    assert "<td>Sales Follow Up</td>" in page and "<td>Win Back</td>" not in page
    assert "1 conversations" in page
    assert "Not reviewed" in page and "Sales Enquiry / Sales Follow Up / Win Back" in page
    assert "as we discussed" in logged_in.get(f"/calls/{first}").get_data(as_text=True)
    assert "purpose,purpose_confidence" in logged_in.get("/calls/export.csv").get_data(as_text=True).splitlines()[0]
    assert "purpose_review" not in logged_in.get("/analyse").get_data(as_text=True)


def test_new_review_prompt_keeps_old_results_and_compares_them(app, logged_in):
    import_csv(app.engine, csv_text([make_row(i, lead_id=f"L{i}") for i in range(1, 4)]))
    current = load_prompts()
    old = {**current, "classify": {**current["classify"], "version": "oldversion1"}}
    ids = pending_call_ids(app.engine, old, "fake-model", review=True, analyse=False)
    for cid in ids:
        process_call(app.engine, FakeClient(outcome="Follow Up"), old, cid, review=True, analyse=False)
    # the new prompt (update, not overwrite): the first call changes outcome
    for n, cid in enumerate(ids):
        process_call(app.engine, FakeClient(outcome="Committed" if n == 0 else "Follow Up"), current, cid,
                     review=True, analyse=False)
    with app.engine.connect() as conn:
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 6   # old rows kept
    page = logged_in.get("/analyse").get_data(as_text=True)
    assert "2 of 3</b> calls reviewed under both versions kept the same outcome" in page
    assert "purpose match the lead history?" in page
    changes = logged_in.get(f"/analyse/review-changes.csv?base=oldversion1&new={current['classify']['version']}")
    lines = changes.get_data(as_text=True).strip().splitlines()
    assert len(lines) == 2 and ids[0] in lines[1] and "Follow Up,Committed" in lines[1]


def test_purpose_vs_lead_history(app):
    from app.review_check import purpose_vs_history
    rows = [make_row(1, lead_id="L1"), make_row(2, lead_id="L2"), make_row(3, lead_id="NULL")]
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    for cid in pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False):
        process_call(app.engine, FakeClient(purpose="Sales Enquiry"), prompts, cid, review=True, analyse=False)
    h = purpose_vs_history(app.engine, prompts["classify"]["version"])
    assert h["total"] == 3 and h["rows"] == ["Sales Enquiry"]
    assert h["table"][("Sales Enquiry", "No lead ID")] == 1
    assert h["confidence"] == {"Medium": 3}


def test_stats_sample_can_be_limited_to_a_purpose(app):
    from app import stats as st
    import_csv(app.engine, csv_text([make_row(i, lead_id=f"L{i}") for i in range(1, 5)]))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model")
    for n, cid in enumerate(ids):
        process_call(app.engine, FakeClient(outcome="Committed" if n % 2 else "Follow Up",
                                            purpose="Sales Enquiry" if n < 3 else "Sales Follow Up"), prompts, cid)
    everyone = st.build_dataset(app.engine, success=("Committed",))
    pitches = st.build_dataset(app.engine, success=("Committed",), purposes=["Sales Enquiry"])
    assert len(everyone) == 4 and len(pitches) == 3
    assert len(st.build_dataset(app.engine, success=("Committed",), purposes=["Sales Enquiry", "Sales Follow Up"])) == 4
    assert len(st.build_dataset(app.engine, success=("Committed",), purpose_confidence=("Medium", "High"))) == 4
    assert len(st.build_dataset(app.engine, success=("Committed",), purpose_confidence=("High",))) == 0


def test_unqualified_calls_are_left_out_of_stats_by_default(app, logged_in):
    from app import stats as st
    import_csv(app.engine, csv_text([make_row(i, lead_id=f"L{i}") for i in range(1, 5)]))
    prompts = load_prompts()
    for n, cid in enumerate(pending_call_ids(app.engine, prompts, "fake-model")):
        process_call(app.engine, FakeClient(outcome="Committed" if n % 2 else "No Commitment",
                                            qualified=["No", "Yes", "Ignored", "Ignored"][n]), prompts, cid)
    assert len(st.build_dataset(app.engine, success=("Committed",))) == 3          # left out by default
    assert len(st.build_dataset(app.engine, success=("Committed",), exclude_unqualified=False)) == 4
    assert "never count as a fail" in logged_in.get("/stats").get_data(as_text=True)
    page = logged_in.get("/calls?qualified=No").get_data(as_text=True)
    assert "1 conversations" in page
    with app.engine.connect() as conn:
        assert sorted(conn.execute(select(classifications.c.qualified)).scalars()) == ["Ignored", "Ignored", "No", "Yes"]
    assert "2 conversations" in logged_in.get("/calls?qualified=Ignored").get_data(as_text=True)


def test_calls_after_a_crm_sale_are_on_board_without_an_ai_call(app, logged_in):
    from app.sequence import prior_sale
    rows = [make_row(1, lead_id="L1"), make_row(3, lead_id="L1"), make_row(5, lead_id="L1"),   # sale dated 2 May
            make_row(2, lead_id="L2"), make_row(4, lead_id="L2"),                              # sold on 2 May's call
            make_row(6, lead_id="NULL")]
    rows[0][13], rows[0][17] = "1", "2026-05-02 00:00:00.000"     # SaleAfterCall, DateSold
    rows[1][13] = rows[2][13] = "0"
    rows[3][11], rows[3][13] = "1", "0"                          # HasSale, SaleAfterCall
    rows[4][13] = "0"
    for r in rows[:3]:
        r[11] = "1"
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    ids = sorted(pending_call_ids(app.engine, prompts, "fake-model"),
                 key=lambda cid: app.engine.connect().execute(select(calls.c.started_at)
                                                              .where(calls.c.call_id == cid)).scalar())
    fake = FakeClient(outcome="Committed")
    results = [process_call(app.engine, fake, prompts, cid) for cid in ids]
    # 1 May (L1, sale to come), 2 May (L2 sold on call), 3 May (L1 after sale), 4 May (L2 after), 5 May, 6 May (no lead)
    assert results == ["Committed", "Committed", "On Board", "On Board", "On Board", "Committed"]
    assert fake.calls == 6                  # 3 conversations x (review + tool analysis); none for On Board
    with app.engine.connect() as conn:
        assert "CRM sale on 02 May 2026" in prior_sale(conn, ids[2])
        assert prior_sale(conn, ids[0]) is None and "sold on the call" not in prior_sale(conn, ids[3])
        board = conn.execute(select(classifications.c.outcome, classifications.c.purpose)
                             .where(classifications.c.call_id == ids[3])).one()
        assert tuple(board) == (None, "On Board")
        assert conn.execute(select(func.count()).select_from(analyses)
                            .where(analyses.c.call_id.in_(ids[2:5]))).scalar() == 0
    assert pending_call_ids(app.engine, prompts, "fake-model") == []
    assert len(st.build_dataset(app.engine, success_source="sale")) == 3      # On Board left out of Stats
    assert "comes after a CRM sale" in logged_in.get(f"/calls/{ids[3]}").get_data(as_text=True)


def test_committed_without_crm_sale_is_checked_against_the_next_call(app, logged_in):
    from app.review_check import committed_without_crm_sale
    rows = [make_row(1, lead_id="A"), make_row(2, lead_id="A"),      # Committed, then still selling
            make_row(3, lead_id="B"), make_row(4, lead_id="B"),      # Committed, then On Board
            make_row(5, lead_id="C")]                                # Committed, nothing after
    for r in rows:
        r[13] = "0"                                                  # no CRM sale anywhere
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    ids = sorted(pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False),
                 key=lambda cid: app.engine.connect().execute(select(calls.c.started_at)
                                                              .where(calls.c.call_id == cid)).scalar())
    for cid, purpose, outcome in zip(ids, ["Sales Enquiry", "Sales Follow Up", "Sales Enquiry", "On Board", "Sales Enquiry"],
                                     ["Committed", "Follow Up", "Committed", "Committed", "Committed"]):
        process_call(app.engine, FakeClient(outcome=outcome, purpose=purpose), prompts, cid, review=True,
                     analyse=False)
        if purpose == "On Board":           # set by code after a CRM sale, never an AI answer
            with app.engine.begin() as conn:
                conn.execute(classifications.update().where(classifications.c.call_id == cid)
                             .values(purpose="On Board"))
    from app.importer import assign_conversations
    from app.sequence import correct_committed
    with app.engine.begin() as conn:
        assert correct_committed(conn) == 1
        assert correct_committed(conn) == 1                       # re-applying is safe
    result = committed_without_crm_sale(app.engine)
    assert result["verdicts"] == {"Corrected to Follow Up: next sales call within 21 days": 1,
                                  "Supported: next conversation is On Board": 1, "No later conversation": 1}
    assert result["contradicted"][0]["call_id"] == ids[0]
    with app.engine.connect() as conn:
        row = conn.execute(select(classifications).where(classifications.c.call_id == ids[0])).mappings().one()
    assert (row["outcome"], row["ai_outcome"]) == ("Follow Up", "Committed") and "1 days later" in row["outcome_note"]
    assert "The AI said <b>Committed</b>" in logged_in.get(f"/calls/{ids[0]}").get_data(as_text=True)
    with app.engine.begin() as conn:                             # the next call is now On Board: undone
        conn.execute(classifications.update().where(classifications.c.call_id == ids[1]).values(purpose="On Board"))
        assert correct_committed(conn) == 0
        assert conn.execute(select(classifications.c.outcome, classifications.c.ai_outcome)
                            .where(classifications.c.call_id == ids[0])).one() == ("Committed", None)
        conn.execute(classifications.update().where(classifications.c.call_id == ids[1]).values(purpose="Sales Follow Up"))
        conn.execute(calls.update().where(calls.c.started_at == datetime(2026, 5, 2, 1)).values(
            started_at=datetime(2026, 5, 30, 1)))                 # next call 29 days later
        correct_committed(conn)
        assert conn.execute(select(classifications.c.outcome).where(
            classifications.c.call_id == ids[0])).scalar() == "No Commitment"
    assert "AI Committed without a CRM sale" in logged_in.get("/analyse").get_data(as_text=True)
    csv_lines = logged_in.get("/analyse/committed-contradicted.csv").get_data(as_text=True).strip().splitlines()
    assert len(csv_lines) == 2 and ids[0] in csv_lines[1]


def test_crm_result_against_ai_outcome_finds_missed_sales(app, logged_in):
    from app.review_check import crm_vs_ai
    rows = [make_row(i, lead_id=f"L{i}") for i in range(1, 5)] + [make_row(5, lead_id="NULL")]
    flags = [("1", "0"), ("1", "0"), ("1", "1"), ("0", "0")]    # (HasSale, SaleAfterCall)
    for r, (has, after) in zip(rows, flags):
        r[11], r[13] = has, after
    rows[4][13] = "NULL"
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    ids = sorted(pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False),
                 key=lambda cid: app.engine.connect().execute(select(calls.c.started_at)
                                                              .where(calls.c.call_id == cid)).scalar())
    for cid, outcome in zip(ids, ["Committed", "Follow Up", "Committed", "No Commitment", "Follow Up"]):
        process_call(app.engine, FakeClient(outcome=outcome), prompts, cid, review=True, analyse=False)
    result = crm_vs_ai(app.engine)
    assert result["table"][("Sold on the call", "Committed")] == 1
    assert result["table"][("Sold on the call", "Follow Up")] == 1
    assert result["totals"] == {"Sold on the call": 2, "Sold after the call": 1, "No sale": 1, "No CRM data": 1}
    assert [m["call_id"] for m in result["missed"]] == [ids[1]]
    assert "CRM result against AI outcome" in logged_in.get("/analyse").get_data(as_text=True)
    lines = logged_in.get("/analyse/missed-sales.csv").get_data(as_text=True).strip().splitlines()
    assert len(lines) == 2 and ids[1] in lines[1]


def test_stats_page_has_purpose_confidence(logged_in):
    page = logged_in.get("/stats?mode=behaviours&s1_purpose=Sales+Enquiry&s1_purpose_conf=high").get_data(as_text=True)
    assert 'name="s1_purpose_conf"' in page and 'value="high" selected' in page


def test_admin_exports_all_data(app, logged_in):
    import io as _io
    import zipfile as _zip
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1"), make_row(2, lead_id="L2")]))
    resp = logged_in.get("/admin/export.zip")
    assert resp.status_code == 200 and resp.mimetype == "application/zip"
    zf = _zip.ZipFile(_io.BytesIO(resp.data))
    assert sorted(zf.namelist()) == ["analyses.csv", "calls.csv", "classifications.csv", "errors.csv"]
    assert len(zf.read("calls.csv").decode().strip().splitlines()) >= 3        # header + 2 calls
    assert "Export all data" in logged_in.get("/admin").get_data(as_text=True)


def test_overwrite_reruns_done_calls_and_replaces_results(app):
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1")]))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model")
    for cid in ids:
        process_call(app.engine, FakeClient(outcome="Committed", hunting=1), prompts, cid)
    assert pending_call_ids(app.engine, prompts, "fake-model") == []                 # nothing left normally
    assert pending_call_ids(app.engine, prompts, "fake-model", overwrite=True) == ids  # overwrite: all again
    for cid in ids:
        process_call(app.engine, FakeClient(outcome="Committed", hunting=4), prompts, cid, overwrite=True)
    with app.engine.connect() as conn:
        rows = conn.execute(select(analyses.c.hunting)).scalars().all()
        assert rows == [4]                                                               # replaced, not added
        assert conn.execute(select(func.count()).select_from(classifications)).scalar() == 1


def test_admin_adds_user_and_rejects_short_password(logged_in):
    token = csrf_from(logged_in.get("/admin").get_data(as_text=True))
    resp = logged_in.post("/admin/users/add", data={"email": "lucy@example.com", "password": "short",
                                                   "csrf_token": token}, follow_redirects=True)
    assert "at least 10 characters" in resp.get_data(as_text=True)
    resp = logged_in.post("/admin/users/add", data={"email": "lucy@example.com", "password": "long-enough-pw",
                                                   "csrf_token": token}, follow_redirects=True)
    assert "lucy@example.com" in resp.get_data(as_text=True)


def test_temperature_is_recorded_and_analyses_export_alone(app, logged_in):
    import csv as _csv
    import io as _io
    from app.analysis import Runner
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1"), make_row(2, lead_id="L2")]))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model", review=False)
    fake = FakeClient()
    fake.ready = lambda: True
    r = Runner()
    ok, _ = r.start(app.engine, client=fake, limit=1, review=False, temperature=0.5, workers=1)
    assert ok and fake.temperature == 0.5
    r._thread.join()
    resp = logged_in.get("/analyses/export.csv")
    assert resp.status_code == 200 and resp.mimetype == "text/csv"
    rows = list(_csv.DictReader(_io.StringIO(resp.get_data(as_text=True))))
    assert len(rows) == 1 and rows[0]["call_id"] in ids and float(rows[0]["temperature"]) == 0.5
    page = logged_in.get("/analyse").get_data(as_text=True)
    assert "Export analyses" in page and "Import calls" not in page



def test_call_page_shows_tagged_sentences(app, logged_in):
    import_csv(app.engine, csv_text([make_row(1, lead_id="L1")]))
    prompts = load_prompts()
    cid = pending_call_ids(app.engine, prompts, "fake-model")[0]
    process_call(app.engine, FakeClient(hunting=1), prompts, cid)
    page = logged_in.get(f"/calls/{cid}").get_data(as_text=True)
    assert "Questions and mirrors" in page and "What made you come to us?" in page and "hunting" in page


def test_pa_export_layout_imports_without_lead_id_or_sale_columns(app):
    """PA's export: UserName (not SalesPerson), a UserID column, no LeadEntityID and no sale columns."""
    header = ["UserName", "UserID", "CallStarted", "CallEnded", "CallDurationInSeconds", "CallDirection",
              "ExternalPhone", "TranscriptionText"]
    text = "external: Hello?  internal: Hi, Alex calling. How are you?  external: Good."
    rows = [header,
            ["Alex P", "1000001", "2026-07-06 02:04:53.000", "2026-07-06 02:06:01.000", "68", "outbound",
             "+61 400 000 001", text],
            ["Alex P", "1000001", "2026-07-06 02:30:00.000", "2026-07-06 02:31:00.000", "60", "inbound",
             "0400 000 001", text],                       # same number, same Sydney day: one conversation
            ["Sam Q", "1000002", "2026-07-06 03:00:00.000", "2026-07-06 03:02:00.000", "120", "inbound",
             "anonymous", text],
            ["Sam Q", "1000002", "2026-07-06 03:10:00.000", "2026-07-06 03:12:00.000", "120", "inbound",
             "anonymous", text]]                          # withheld numbers are never joined
    result = import_csv(app.engine, csv_text(rows))
    assert result["inserted"] == 4 and result["skipped"] == 0 and result["merged"] == 1
    with app.engine.connect() as conn:
        got = conn.execute(select(calls.c.salesperson, calls.c.lead_id, calls.c.phone_hash, calls.c.has_sale,
                                  calls.c.conversation_id).order_by(calls.c.started_at)).all()
    assert [g.salesperson for g in got] == ["Alex P", "Alex P", "Sam Q", "Sam Q"]
    assert all(g.lead_id is None and g.has_sale is None for g in got)
    assert got[0].phone_hash and got[0].phone_hash == got[1].phone_hash
    assert got[2].phone_hash is None and got[3].phone_hash is None
    assert len({g.conversation_id for g in got}) == 3
    assert import_csv(app.engine, csv_text(rows))["inserted"] == 0      # re-import adds nothing


def test_without_crm_data_ai_committed_is_never_corrected_and_stats_says_so(app, logged_in):
    """PA's export has no sale columns: a missing CRM sale is not evidence against an AI Committed."""
    from app.sequence import committed_checks, correct_committed, has_crm_data
    header = ["UserName", "UserID", "CallStarted", "CallEnded", "CallDurationInSeconds", "CallDirection",
              "ExternalPhone", "TranscriptionText"]
    text = "external: Hello?  internal: Hi, Alex calling. What made you call? How long has it been?  external: Fine."
    rows = [header] + [["Alex P", "1", f"2026-07-0{d} 02:00:00.000", f"2026-07-0{d} 02:05:00.000", "300",
                        "outbound", "+61 400 000 001", text] for d in (1, 2)]
    import_csv(app.engine, csv_text(rows))
    prompts = load_prompts()
    with app.engine.connect() as conn:
        first, second = conn.execute(select(calls.c.call_id).order_by(calls.c.started_at)).scalars().all()
    process_call(app.engine, FakeClient(outcome="Committed", purpose="Sales Enquiry"), prompts, first, review=True)
    process_call(app.engine, FakeClient(outcome="Follow Up", purpose="Sales Enquiry"), prompts, second, review=True)
    with app.engine.begin() as conn:
        assert not has_crm_data(conn) and committed_checks(conn) == [] and correct_committed(conn) == 0
        outcome = conn.execute(select(classifications.c.outcome).where(classifications.c.call_id == first)).scalar()
    assert outcome == "Committed"
    page = logged_in.get("/stats?mode=behaviours").get_data(as_text=True)
    assert 'name="success" value="ai" checked' in page and "no CRM sale data imported yet" in page


def test_not_sales_and_sale_type_none_always_go_together():
    from app.analysis import parse_classification
    def both(outcome, sale_type):
        c = parse_classification({"Outcome": outcome, "Sale Type": sale_type})
        return c["outcome"], c["sale_type"]
    assert both("Not Sales", "None") == ("Not Sales", "None")
    assert both("Committed", "None") == ("Not Sales", "None")           # nothing sold: no sales outcome
    assert both("Not Sales", "Upsell") == ("Not Sales", "None")
    assert both("Not Relevant", "None") == ("Not Relevant", "None")     # a voicemail stays Not Relevant
    assert both("Buy In", "Upsell") == ("Buy In", "Upsell")


def test_sale_type_drives_tool_review_stats_and_calls_page(app, logged_in):
    from app import stats as st
    import_csv(app.engine, csv_text([make_row(i, lead_id=f"L{i}") for i in range(1, 5)]))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model")
    answers = [("Committed", "Sales Enquiry", "New Business"), ("No Commitment", "Client Support", "Upsell"),
               ("Committed", "Cancellation", "Retention"), ("Not Sales", "Client Support", "None")]
    fake_calls = 0
    for cid, (outcome, purpose, sale_type) in zip(ids, answers):
        fake = FakeClient(outcome=outcome, purpose=purpose, sale_type=sale_type)
        assert process_call(app.engine, fake, prompts, cid) == outcome
        fake_calls += fake.calls
    assert fake_calls == 7                     # review for all 4, tool review for the 3 sales conversations
    assert pending_call_ids(app.engine, prompts, "fake-model") == []        # Not Sales needs nothing more
    everyone = st.build_dataset(app.engine, success=("Committed",))
    assert len(everyone) == 3 and everyone["outcome"].sum() == 2            # Not Sales is left out
    upsells = st.build_dataset(app.engine, success=("Committed",), sale_types=["Upsell"])
    assert len(upsells) == 1 and upsells["outcome"].sum() == 0
    assert len(st.build_dataset(app.engine, success=("Committed",), sale_types=["New Business", "Retention"])) == 2
    page = logged_in.get("/stats?mode=behaviours&s1_sale_type=Upsell").get_data(as_text=True)
    assert 'name="s1_sale_type" value="Upsell" checked' in page
    page = logged_in.get("/calls?sale_type=Retention").get_data(as_text=True)
    assert "1 conversations" in page and "<td>Retention</td>" in page and "1 / 1 / 1" in page


def test_check_page_purpose_against_sale_type_without_crm_or_lead_ids(app, logged_in):
    from sqlalchemy import update
    from app.review_check import purpose_vs_sale_type
    import_csv(app.engine, csv_text([make_row(i) for i in range(1, 5)]))    # no lead IDs, no CRM data
    with app.engine.begin() as conn:
        conn.execute(update(calls).values(has_sale=None, sale_after_call=None, lead_id=None))
    prompts = load_prompts()
    ids = pending_call_ids(app.engine, prompts, "fake-model", review=True, analyse=False)
    answers = [("Committed", "Sales Enquiry", "New Business"), ("Not Sales", "Sales Enquiry", "None"),
               ("Buy In", "Client Support", "Upsell"), ("Not Sales", "Client Support", "None")]
    for cid, (outcome, purpose, sale_type) in zip(ids, answers):
        process_call(app.engine, FakeClient(outcome=outcome, purpose=purpose, sale_type=sale_type), prompts, cid,
                     review=True, analyse=False)
    check = purpose_vs_sale_type(app.engine)
    assert check["total"] == len(ids) and check["unexpected"] == 1         # the Sales Enquiry reviewed as None
    assert check["by_purpose"][("Client Support", "Upsell")] == 1
    assert check["by_outcome"][("None", "Not Sales")] == 2
    page = logged_in.get("/analyse").get_data(as_text=True)
    assert "Purpose against sale type" in page and "Sale type against outcome" in page
    assert "CRM result against AI outcome" not in page                      # nothing to compare yet
    assert "purpose match the lead history?" not in page
    assert "purpose=Sales+Enquiry&amp;sale_type=None" in page
