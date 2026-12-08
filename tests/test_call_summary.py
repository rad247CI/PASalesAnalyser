import re

from sqlalchemy import select

from app.db import analyses, calls, classifications
from app.importer import import_csv
from app.routes import counts
from conftest import csv_text, make_row


LABELS = [
    "Imported", "Analysed", "Reviewed", "Not Relevant",
    "CRM: Sold", "AI review: Sale", "AI Review: Buy In",
]


def summary_tiles(client):
    response = client.get("/calls")
    assert response.status_code == 200
    section = re.search(r'<section class="calls-summary">(.*?)</section>',
                        response.get_data(as_text=True), re.S).group(1)
    return [(int(value), label) for value, label in
            re.findall(r"<b>(\d+)</b>\s*<span>(.*?)</span>", section, re.S)]


def test_empty_summary_has_seven_zero_counts(logged_in):
    assert summary_tiles(logged_in) == [(0, label) for label in LABELS]


def test_summary_counts_latest_reviews_and_deduplicates_sales(app, logged_in):
    # Two raw calls in one conversation, plus three other conversations.
    rows = [make_row(1, lead_id="A"), make_row(1, lead_id="A"),
            make_row(2, lead_id="B"), make_row(3, lead_id="C"), make_row(4, lead_id="D")]
    rows[1][1] = "2026-05-01 01:10:00.000"
    rows[1][2] = "2026-05-01 01:15:00.000"
    import_csv(app.engine, csv_text(rows))
    with app.engine.begin() as conn:
        ids = dict(conn.execute(select(calls.c.lead_id, calls.c.conversation_id)).all())
        conn.execute(calls.update().values(sale_after_call=None))
        # Both member calls show a CRM sale, including a later cancellation.
        conn.execute(calls.update().where(calls.c.lead_id == "A").values(
            sale_after_call=1, sale_cancelled=1))
        conn.execute(calls.update().where(calls.c.lead_id == "B").values(sale_after_call=0))
        # A sale can exist without any AI analysis or review.
        conn.execute(calls.update().where(calls.c.lead_id == "D").values(sale_after_call=1))
        conn.execute(analyses.insert(), [
            {"call_id": ids["A"], "prompt_version": version, "model": "test"}
            for version in ("old", "new")
        ])
        conn.execute(classifications.insert(), [
            {"call_id": ids["A"], "prompt_version": "old", "model": "test", "outcome": "Buy In"},
            {"call_id": ids["A"], "prompt_version": "new", "model": "test", "outcome": "Committed"},
            {"call_id": ids["B"], "prompt_version": "new", "model": "test", "outcome": "Buy In"},
            {"call_id": ids["C"], "prompt_version": "new", "model": "test", "outcome": "Not Relevant"},
        ])
    assert summary_tiles(logged_in) == list(zip([5, 1, 3, 1, 2, 1, 1], LABELS))
    # These remain overall totals, independent of Calls table filters.
    with app.test_request_context("/calls?outcome=Buy+In&start=2099-01-01"):
        result = counts()
    assert (result["total"], result["reviewed"], result["crm_sold"]) == (5, 3, 2)


def test_crm_sale_without_conversation_id_is_counted(app):
    with app.engine.begin() as conn:
        conn.execute(calls.insert(), [
            {"call_id": "legacy-sold", "sale_after_call": 1},
            {"call_id": "legacy-unsold", "sale_after_call": 0},
            {"call_id": "legacy-unknown", "sale_after_call": None},
        ])
    with app.test_request_context():
        assert counts()["crm_sold"] == 1


def test_crm_sold_includes_sales_made_on_the_call(app):
    with app.engine.begin() as conn:
        conn.execute(calls.insert(), [
            {"call_id": "sold-after", "has_sale": 1, "sale_after_call": 1},
            {"call_id": "sold-on-call", "has_sale": 1, "sale_after_call": 0},
            {"call_id": "not-sold", "has_sale": 0, "sale_after_call": 0},
        ])
    with app.test_request_context():
        assert counts()["crm_sold"] == 2
